#!/usr/bin/env python3
"""Illustrative dense pretraining budget after reserving a serving fleet.

No cluster discovery, hardware benchmarking, or job submission is performed.
Serving capacity and active MFU must be measured for the intended workload.
Model-state memory assumes BF16 weights/gradients, FP32 master weights, and
FP32 Adam moments; the state budget excludes activations and runtime buffers.
See https://shalfun.github.io/blog/gpu-budget.html for the evidence and limits.
"""
import argparse
import json
import math

DEFAULTS = {
    "total_gpus": 256, "replica_gpus": 8, "peak_rps": 24, "replica_rps": 4,
    "margin": 80, "failure_replicas": 1, "platform_gpus": 8,
    "tp": 8, "pp": 1, "days": 30, "peak_tflops": 989, "mfu": 40,
    "availability": 90, "tokens_t": 1, "work_multiplier": 1,
    "tokens_per_param": 20, "state_gib": 40, "zero": 1,
}
INTEGER_FIELDS = {
    "total_gpus", "replica_gpus", "failure_replicas", "platform_gpus", "tp", "pp", "zero"
}
NONNEGATIVE_FIELDS = {"peak_rps", "failure_replicas", "platform_gpus", "zero"}


def calculate(**inputs):
    unknown = set(inputs) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown inputs: " + ", ".join(sorted(unknown)))
    v = {**DEFAULTS, **inputs}
    for key, value in v.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or (value < 0 if key in NONNEGATIVE_FIELDS else value <= 0)
                or (key in INTEGER_FIELDS and (int(value) != value or value > 2**53 - 1))):
            raise ValueError("Invalid input: " + key)
    if (any(v[k] > 100 for k in ("margin", "mfu", "availability"))
            or v["zero"] > 3 or v["work_multiplier"] < 1):
        raise ValueError("Input outside supported range")
    capacity = v["margin"] / 100 * v["replica_rps"]
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError("Capacity outside numeric range")
    demand = v["peak_rps"] / capacity
    if not math.isfinite(demand):
        raise ValueError("Replica count outside numeric range")
    replicas = 0 if v["peak_rps"] == 0 else math.ceil(demand) + v["failure_replicas"]
    serving = replicas * v["replica_gpus"]
    residual = v["total_gpus"] - serving - v["platform_gpus"]
    group = v["tp"] * v["pp"]
    if any(abs(n) > 2**53 - 1 for n in (replicas, serving, residual, group)):
        raise ValueError("Device count outside exact numeric range")
    training = int(residual // group * group) if residual >= 0 else 0
    result = {
        "status": "serving-infeasible" if residual < 0 else "no-training-group" if not training else "ok",
        "replicas": replicas, "serving_gpus": serving,
        "platform_gpus": v["platform_gpus"], "training_gpus": training,
        "stranded_gpus": residual - training if residual >= 0 else 0,
        "shortfall_gpus": max(0, -residual), "dp": training / group, "flops": 0,
        "compute_params_b": None, "state_params_b": None, "screened_params_b": None,
        "ratio_params_b": None, "ratio_tokens_b": None, "days_70b": None,
    }
    if result["status"] != "ok":
        return result
    rate = training * v["peak_tflops"] * 1e12 * v["mfu"] / 100 * v["availability"] / 100
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Compute rate outside numeric range")
    flops = rate * v["days"] * 86400
    dp = result["dp"]
    state_bytes = (16, 4 + 12 / dp, 2 + 14 / dp, 16 / dp)[int(v["zero"])]
    state_params = v["state_gib"] * 2**30 * group / state_bytes
    compute_params = flops / (6 * v["work_multiplier"] * v["tokens_t"] * 1e12)
    ratio_params = min(state_params, math.sqrt(flops / (6 * v["work_multiplier"] * v["tokens_per_param"])))
    result.update(
        flops=flops, compute_params_b=compute_params / 1e9, state_params_b=state_params / 1e9,
        screened_params_b=min(compute_params, state_params) / 1e9,
        ratio_params_b=ratio_params / 1e9, ratio_tokens_b=ratio_params * v["tokens_per_param"] / 1e9,
        days_70b=6 * v["work_multiplier"] * 70e9 * v["tokens_t"] * 1e12 / rate / 86400,
    )
    if any(not math.isfinite(result[key]) or result[key] <= 0 for key in (
        "flops", "compute_params_b", "state_params_b", "screened_params_b",
        "ratio_params_b", "ratio_tokens_b", "days_70b"
    )):
        raise ValueError("Result outside numeric range")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    descriptions = {
        "total_gpus": "Total homogeneous devices",
        "replica_gpus": "Devices per serving replica",
        "peak_rps": "Peak requests/second; zero means no serving replicas",
        "replica_rps": "Measured SLO-constrained requests/second per replica",
        "margin": "Operating capacity percentage (0,100]; use 100 if already discounted",
        "failure_replicas": "Additional complete serving replicas for failures",
        "platform_gpus": "Other committed/reserved devices, distinct from failure replicas",
        "tp": "Tensor parallel degree", "pp": "Pipeline parallel degree; CP is not modeled",
        "days": "Training window in days",
        "peak_tflops": "Dense per-GPU peak at chosen precision, in TFLOP/s",
        "mfu": "Active training MFU percentage (0,100]",
        "availability": "Time availability percentage (0,100], excluding only gaps not in MFU",
        "tokens_t": "Fixed training data budget in trillions of tokens",
        "work_multiplier": "Work correction >=1; avoid double-counting work already in MFU",
        "tokens_per_param": "Alternative data/parameter ratio; 20 is an illustration, not a guarantee",
        "state_gib": "Per-rank GiB available for model states AFTER activations/buffers/margin",
        "zero": "Idealized state sharding stage 0/1/2/3",
    }
    for key, value in DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), default=value,
                            type=int if key in INTEGER_FIELDS else float,
                            help=descriptions[key] + " (default: %(default)s)")
    args = vars(parser.parse_args())
    try:
        result = calculate(**args)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"assumptions": args, "result": result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
