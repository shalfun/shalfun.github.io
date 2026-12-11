#!/usr/bin/env node
'use strict';
/* Independent dimensional examples for the public MFU teaching model. */
const fs = require('fs');
const path = require('path');
const model = require('../blog/assets/infra-model.js');
const checks = [];
function check(name, passed, detail) { checks.push({check: name, passed: Boolean(passed), detail}); }
function close(name, actual, expected) {
  check(name, Math.abs(actual - expected) <= 1e-12 * Math.max(1, Math.abs(expected)), {actual, expected});
}
const a = model.calculate();
close('100 TFLOP / 250 TFLOP available gives 40 percent', a.denseMfu, 0.4);
close('25 TFLOP / 100 TFLOP available gives 25 percent', a.sparseMfu, 0.25);
close('250 ms / 100 ms gives 2.5x speed', a.speedup, 2.5);
close('Unexecuted dense work would misleadingly report 100 percent', a.denseEquivalent, 1);
check('Faster step can have lower MFU', a.speedup > 1 && a.sparseMfu < a.denseMfu);
const b = model.calculate({elapsedMs: 350});
close('Overhead case MFU', b.sparseMfu, 1 / 14);
close('Overhead case slowdown', b.speedup, 5 / 7);
close('Overhead case work is unchanged', b.workTf, a.workTf);
check('Fewer FLOPs need not mean a faster step', b.speedup < 1);
const c = model.calculate({elapsedMs: 80});
close('Fixed-work optimization raises MFU to 31.25 percent', c.sparseMfu, 0.3125);
close('Fixed-work optimization improves speed to 3.125x', c.speedup, 3.125);
close('Dense-equivalent ratio can exceed hardware utilization bound', c.denseEquivalent, 1.25);
close('At fixed work MFU and speed improve by the same ratio', c.sparseMfu / a.sparseMfu, c.speedup / a.speedup);
close('Peak-boundary case is 100 percent', model.calculate({workTf: 80, elapsedMs: 80}).sparseMfu, 1);
close('Slow low-work boundary is 2.5 percent', model.calculate({workTf: 10, elapsedMs: 400}).sparseMfu, 0.025);
close('Equal elapsed time is equal speed', model.calculate({elapsedMs: 250}).speedup, 1);
close('Changing work alone leaves speed unchanged', model.calculate({workTf: 50}).speedup, a.speedup);
close('Changing work alone doubles MFU', model.calculate({workTf: 50}).sparseMfu, 0.5);
const grid = [];
for (let workTf = 10; workTf <= 80; workTf += 5) {
  for (let elapsedMs = 80; elapsedMs <= 400; elapsedMs += 10) grid.push(model.calculate({workTf, elapsedMs}));
}
check('All 495 UI combinations have finite physical MFU', grid.length === 495 && grid.every(r => Number.isFinite(r.sparseMfu) && r.sparseMfu > 0 && r.sparseMfu <= 1));
check('Work ratio times speed equals MFU ratio', grid.every(r => Math.abs(r.sparseMfu / r.denseMfu - r.workTf / 100 * r.speedup) < 1e-12));
check('Dense-equivalent overstatement is exactly the work ratio', grid.every(r => Math.abs(r.denseEquivalent / r.sparseMfu - 100 / r.workTf) < 1e-12));
for (const [name, input] of [
 ['zero work', {workTf: 0}], ['negative work', {workTf: -1}], ['excess work', {workTf: 81}],
 ['zero time', {elapsedMs: 0}], ['too short time', {elapsedMs: 79}], ['too long time', {elapsedMs: 401}],
 ['NaN', {workTf: NaN}], ['infinite time', {elapsedMs: Infinity}], ['string', {elapsedMs: '100'}],
 ['unknown key', {gpus: 8}], ['null object', null], ['array', []], ['scalar input', 100]
]) {
 let rejected = false;
 try { model.calculate(input); } catch (e) { rejected = e instanceof RangeError; }
 check('Reject ' + name, rejected);
}
// Independently check the article's physical unit conversions against stated literals.
close('Global cache layout includes scale bytes', (3 / 2 + 1) * ((512 / 2 + 512 / 16) + (128 / 2 + 128 / 32)), 890);
close('1,048,576-token raw global payload in MiB', 1048576 * 890 / 1024 / 1024, 890);
close('Raw global payload in GiB', 1048576 * 890 / Math.pow(1024, 3), 0.869140625);
close('Idealized FP8/BF16 expert arithmetic intensity', 6 * 5120 * 2304 / (5120 + 2 * 5120), 4608);
close('Hierarchical decoder candidate cap', 2048 * 8, 16384);
const failures = checks.filter(x => !x.passed);
const report = {scope: 'Hypothetical MFU illustration and stated article arithmetic; no GPU or model measurements', checks: checks.length, passed: checks.length - failures.length, failures, results: checks};
const flag = process.argv.indexOf('--report');
if (flag !== -1) {
 if (!process.argv[flag + 1]) throw new Error('--report requires a path');
 const target = path.resolve(process.argv[flag + 1]);
 fs.mkdirSync(path.dirname(target), {recursive: true});
 fs.writeFileSync(target, JSON.stringify(report, null, 2) + '\n');
}
console.log(JSON.stringify({checks: report.checks, passed: report.passed, failures}, null, 2));
process.exitCode = failures.length ? 1 : 0;
