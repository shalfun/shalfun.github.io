#!/usr/bin/env python3
"""Check the educational calculators against independent cases and invariants.

Requires Python 3 and Node.js; no hardware or model service is contacted.
Run from any directory, optionally with --report path/to/results.json.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gpu_budget", ROOT / "blog/resources/gpu_budget.py")
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)

INPUT_NAMES = dict(zip(budget.DEFAULTS, (
    "totalGpus", "replicaGpus", "peakRps", "replicaRps", "margin", "failureReplicas",
    "platformGpus", "tp", "pp", "days", "peakTflops", "mfu", "availability",
    "tokensT", "workMultiplier", "tokensPerParam", "stateGib", "zero"
)))
OUTPUT_NAMES = {
    "serving_gpus": "servingGpus", "platform_gpus": "platformGpus",
    "training_gpus": "trainingGpus", "stranded_gpus": "strandedGpus",
    "shortfall_gpus": "shortfallGpus", "compute_params_b": "computeParamsB",
    "state_params_b": "stateParamsB", "screened_params_b": "screenedParamsB",
    "ratio_params_b": "ratioParamsB", "ratio_tokens_b": "ratioTokensB", "days_70b": "days70B",
}


def close(actual, expected):
    if expected is None or isinstance(expected, str):
        return actual == expected
    return isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    cases = [
        ("article default", {}, {
            "status": "ok", "replicas": 9, "serving_gpus": 72, "platform_gpus": 8,
            "training_gpus": 176, "stranded_gpus": 0, "dp": 22, "flops": 1.6242259968e23,
            "compute_params_b": 27.07043328, "state_params_b": 75.5914244096,
            "screened_params_b": 27.07043328, "ratio_params_b": 36.79023870539575,
            "ratio_tokens_b": 735.804774107915, "days_70b": 77.5754114564,
        }),
        ("half traffic", {"peak_rps": 12}, {"serving_gpus": 40, "training_gpus": 208, "compute_params_b": 31.99233024}),
        ("double traffic", {"peak_rps": 48}, {"serving_gpus": 128, "training_gpus": 120, "compute_params_b": 18.4571136}),
        ("no training allocation", {"peak_rps": 96}, {"status": "no-training-group", "serving_gpus": 248, "training_gpus": 0, "compute_params_b": None}),
        ("serving overload", {"peak_rps": 120}, {"status": "serving-infeasible", "serving_gpus": 312, "shortfall_gpus": 64, "compute_params_b": None}),
        ("zero traffic", {"peak_rps": 0}, {"serving_gpus": 0, "replicas": 0, "training_gpus": 248}),
        ("incomplete training group", {"total_gpus": 86}, {"status": "no-training-group", "training_gpus": 0, "stranded_gpus": 6}),
        ("round cards to a group", {"total_gpus": 259}, {"training_gpus": 176, "stranded_gpus": 3, "dp": 22}),
        ("larger TP and PP group", {"tp": 16, "pp": 2}, {"training_gpus": 160, "stranded_gpus": 16, "dp": 5}),
        ("no state sharding", {"zero": 0}, {"state_params_b": 21.47483648, "screened_params_b": 21.47483648}),
        ("memory binds both data plans", {"state_gib": 1}, {"screened_params_b": 1.88978561024, "ratio_params_b": 1.88978561024, "ratio_tokens_b": 37.7957122048}),
        ("half training time", {"days": 15}, {"compute_params_b": 13.53521664}),
        ("half active MFU", {"mfu": 20}, {"compute_params_b": 13.53521664}),
        ("half availability", {"availability": 45}, {"compute_params_b": 13.53521664}),
        ("double fixed data", {"tokens_t": 2}, {"compute_params_b": 13.53521664, "ratio_params_b": 36.79023870539575}),
        ("double work correction", {"work_multiplier": 2}, {"compute_params_b": 13.53521664, "days_70b": 155.1508229128}),
        ("remove failure reserve", {"failure_replicas": 0}, {"serving_gpus": 64, "training_gpus": 184}),
        ("capacity already discounted", {"margin": 100}, {"serving_gpus": 56, "training_gpus": 192}),
        ("exact replica boundary", {"peak_rps": 25.6}, {"replicas": 9, "serving_gpus": 72}),
        ("cross replica boundary", {"peak_rps": 25.601}, {"replicas": 10, "serving_gpus": 80}),
    ]
    cases += [(f"DP one, ZeRO {stage}", {"total_gpus": 88, "zero": stage},
               {"training_gpus": 8, "dp": 1, "state_params_b": 21.47483648}) for stage in range(4)]
    invalid = [
        {"replica_rps": 0}, {"margin": 0}, {"mfu": 0}, {"availability": 101},
        {"days": -1}, {"tokens_t": 0}, {"tp": 1.5}, {"pp": 0},
        {"state_gib": 0}, {"zero": 4}, {"total_gpus": True}, {"peak_rps": -1},
        {"peak_rps": "24"}, {"peak_rps": None}, {"unexpected": 1},
        {"work_multiplier": 0.5}, {"tokens_per_param": 0}, {"failure_replicas": 0.5},
        {"peak_tflops": 1e308}, {"replica_rps": 1e-300, "margin": 1e-300},
        {"tp": 2**52, "pp": 8},
    ]
    js_inputs = [{INPUT_NAMES.get(k, k): v for k, v in inp.items()} for _, inp, _ in cases]
    js_invalid = [{INPUT_NAMES.get(k, k): v for k, v in inp.items()} for inp in invalid]
    program = r"""
const api = require(process.argv[1]);
const data = JSON.parse(require('fs').readFileSync(0, 'utf8'));
function rejects(v) { try { api.fleet(v); return false; } catch (_) { return true; } }
console.log(JSON.stringify({
  fleet: data.cases.map(v => api.fleet(v)), invalid: data.invalid.map(rejects),
  nonfinite: [NaN, Infinity, -Infinity].map(v => rejects({peakRps:v})),
  latent: [api.latent(20,15,20), api.latent(20,60,20)],
  attention: [api.attention(40,8,8),api.attention(80,8,8),api.attention(10,8,12),api.attention(0,8,0)]
}));
"""
    js = json.loads(subprocess.check_output(
        ["node", "-e", program, str(ROOT / "blog/assets/compute-models.js")],
        input=json.dumps({"cases": js_inputs, "invalid": js_invalid}), text=True
    ))
    checks = []

    def check(label, passed, detail=None):
        checks.append({"check": label, "passed": bool(passed), "details": detail})

    for (label, inputs, expected), browser in zip(cases, js["fleet"]):
        python = budget.calculate(**inputs)
        check(label + ": independent expected values", all(close(python.get(k), v) for k, v in expected.items()), expected)
        check(label + ": Python/JavaScript agree", all(close(browser.get(OUTPUT_NAMES.get(k, k)), v) for k, v in python.items()))
        total = inputs.get("total_gpus", 256)
        accounted = python["serving_gpus"] + python["platform_gpus"] + python["training_gpus"] + python["stranded_gpus"]
        check(label + ": exact fleet accounting", accounted == total + python["shortfall_gpus"])
        if python["status"] != "ok":
            check(label + ": no parameter claim without a training group", all(python[k] is None for k in (
                "compute_params_b", "state_params_b", "screened_params_b", "ratio_params_b", "ratio_tokens_b", "days_70b"
            )))
    for inputs, rejected in zip(invalid, js["invalid"]):
        try:
            budget.calculate(**inputs)
            py_rejected = False
        except ValueError:
            py_rejected = True
        check("Both reject invalid input " + str(inputs), py_rejected and rejected)
    for value, rejected in zip((float("nan"), float("inf"), float("-inf")), js["nonfinite"]):
        try:
            budget.calculate(peak_rps=value)
            py_rejected = False
        except ValueError:
            py_rejected = True
        check("Both reject nonfinite " + str(value), py_rejected and rejected)
    for row, expected in zip(js["latent"], [720, 1620]):
        check("Latent full-path time " + str(expected), row["baselineMs"] == 1400 and row["latentMs"] == expected and close(row["speedup"], 1400 / expected))
    for row, expected in zip(js["attention"], [.73, .38, 1.0325, 1]):
        check("Attention full-path fraction " + str(expected), close(row["fraction"], expected) and close(row["speedup"], 1 / expected))
    check("KV example uses binary GiB and all layers", 2 * 2 * 80 * 8 * 128 * 32768 == 10 * 2**30)
    result = {"date": "2026-11-30", "scope": "Arithmetic and software behavior; no hardware measurements", "checks": checks}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    failures = [c for c in checks if not c["passed"]]
    print(json.dumps({"checks": len(checks), "passed": len(checks) - len(failures), "failures": failures}, indent=2))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
