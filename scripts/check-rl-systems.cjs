#!/usr/bin/env node
'use strict';
/* Independent worked examples and boundary checks for the RL fleet illustration. */
const fs = require('fs');
const path = require('path');
const model = require('../blog/assets/rl-systems-model.js');
const checks = [];
function check(label, passed, actual) {
  checks.push({check: label, passed: Boolean(passed), actual: actual});
}
function close(label, actual, expected) {
  check(label, Math.abs(actual - expected) <= 1e-10 * Math.max(1, Math.abs(expected)), {actual, expected});
}
function rejects(label, input) {
  let rejected = false;
  try { model.calculate(input); } catch (error) { rejected = error instanceof RangeError; }
  check(label, rejected);
}
const base = model.calculate();
for (const [key, expected] of Object.entries({rolloutSeconds: 192, learnerSeconds: 160,
  colocateSeconds: 192, cycleSeconds: 200, firstBatchSeconds: 360, speedup: 0.96,
  rolloutGpus: 40, learnerGpus: 24, bestRolloutGpus: 40, bestCycleSeconds: 200})) {
  close('Default ' + key, base[key], expected);
}
const noOverhead = model.calculate({colocateOverhead: 0, splitOverhead: 0});
close('Linear full-fleet work takes 180 seconds', noOverhead.colocateSeconds, 180);
close('Eight-GPU grouping raises best linear split to 192 seconds', noOverhead.bestCycleSeconds, 192);
check('Ideal linear overlap does not create fleet capacity', noOverhead.bestCycleSeconds >= 180);
close('First-batch fill remains serial across the two pools', noOverhead.firstBatchSeconds, 352);

const half = model.calculate({rolloutGpus: 32});
close('Half the GPUs doubles ideal-linear rollout time', half.rolloutSeconds, 240);
close('Half the GPUs doubles ideal-linear learner time', half.learnerSeconds, 120);
close('Half-and-half cadence includes publication overhead', half.cycleSeconds, 248);
const learnerStarved = model.calculate({rolloutGpus: 48});
close('Overallocating rollout shifts bottleneck to learner', learnerStarved.cycleSeconds, 248);
close('Overallocated rollout phase', learnerStarved.rolloutSeconds, 160);
close('Quarter-fleet learner phase', learnerStarved.learnerSeconds, 240);

const diminishing = model.calculate({rolloutGpus: 48, beta: 0.5});
close('Square-root scaling rollout closed form', diminishing.rolloutSeconds, 80 * Math.sqrt(3));
close('Square-root scaling learner closed form', diminishing.learnerSeconds, 120);
close('Square-root scaling cadence', diminishing.cycleSeconds, 80 * Math.sqrt(3) + 8);
close('Square-root scaling best allowed split', diminishing.bestRolloutGpus, 48);
check('Diminishing returns can favor smaller parallel pools', diminishing.speedup > 1);

const discarded = model.calculate({discardPct: 25});
close('Three retained groups require four equal-cost generated groups', discarded.rolloutSeconds, 256);
close('Discard leaves learner retained-batch work unchanged', discarded.learnerSeconds, 160);
close('Discard increases steady-state interval', discarded.cycleSeconds, 264);
close('Discard increases first-batch delay', discarded.firstBatchSeconds, 424);
close('Discard moves preferred allocation', discarded.bestRolloutGpus, 48);
close('Preferred allocation with 25 percent discard', discarded.bestCycleSeconds, 248);
const manyDiscarded = model.calculate({discardPct: 50});
close('Half of generated groups retained doubles rollout work', manyDiscarded.rolloutSeconds, 384);
close('Half discarded cadence', manyDiscarded.cycleSeconds, 392);

const moreColocateCost = model.calculate({colocateOverhead: 22});
close('Colocated overhead affects colocated cycle only', moreColocateCost.colocateSeconds, 202);
close('Colocated overhead does not change split interval', moreColocateCost.cycleSeconds, 200);
const moreSplitCost = model.calculate({splitOverhead: 18});
close('Split overhead increases cadence one-for-one', moreSplitCost.cycleSeconds, 210);
close('Split overhead increases first batch one-for-one', moreSplitCost.firstBatchSeconds, 370);
close('Split overhead leaves full-fleet serial cycle unchanged', moreSplitCost.colocateSeconds, 192);

const allocations = [8, 16, 24, 32, 40, 48, 56];
const results = allocations.map(rolloutGpus => model.calculate({rolloutGpus}));
check('Every allowed allocation conserves all 64 GPUs', results.every(r => r.rolloutGpus + r.learnerGpus === 64));
check('Every allowed allocation keeps at least one group per pool', results.every(r => r.rolloutGpus >= 8 && r.learnerGpus >= 8));
check('Adding rollout GPUs reduces rollout time', results.every((r, i) => i === 0 || r.rolloutSeconds < results[i - 1].rolloutSeconds));
check('Adding rollout GPUs increases learner time', results.every((r, i) => i === 0 || r.learnerSeconds > results[i - 1].learnerSeconds));
check('First batch includes the shorter pipeline phase too', results.every(r => Math.abs(r.firstBatchSeconds - r.cycleSeconds - Math.min(r.rolloutSeconds, r.learnerSeconds)) < 1e-9));
const betaSweep = [0.4, 0.5, 0.75, 1].map(beta => model.calculate({beta}));
check('Stronger full-fleet scaling increases the cost of splitting it', betaSweep.every((r, i) => i === 0 || r.cycleSeconds > betaSweep[i - 1].cycleSeconds));
const dropSweep = [0, 5, 25, 50, 99].map(discardPct => model.calculate({discardPct}));
check('Increasing discard cannot improve cadence at fixed split', dropSweep.every((r, i) => i === 0 || r.cycleSeconds >= dropSweep[i - 1].cycleSeconds));

for (const [label, input] of [
  ['no rollout pool', {rolloutGpus: 0}], ['no learner pool', {rolloutGpus: 64}],
  ['fractional allocation', {rolloutGpus: 39.5}], ['incomplete eight-GPU group', {rolloutGpus: 12}],
  ['negative discard', {discardPct: -1}], ['all groups discarded', {discardPct: 100}],
  ['negative exponent', {beta: -0.1}], ['unsupported superlinear exponent', {beta: 1.1}],
  ['negative colocated overhead', {colocateOverhead: -1}], ['negative split overhead', {splitOverhead: -1}],
  ['NaN', {beta: NaN}], ['infinite discard', {discardPct: Infinity}],
  ['infinite overhead', {splitOverhead: Infinity}], ['string input', {rolloutGpus: '40'}],
  ['unknown parameter', {totalGpus: 128}]
]) rejects('Reject ' + label, input);

const failures = checks.filter(c => !c.passed);
const report = {scope: 'Teaching-model arithmetic and input boundaries, not RL or hardware measurements',
  checks: checks.length, passed: checks.length - failures.length, failures: failures, results: checks};
const flag = process.argv.indexOf('--report');
if (flag !== -1) {
  if (!process.argv[flag + 1]) throw new Error('--report requires a path');
  const file = path.resolve(process.argv[flag + 1]);
  fs.mkdirSync(path.dirname(file), {recursive: true});
  fs.writeFileSync(file, JSON.stringify(report, null, 2) + '\n');
}
console.log(JSON.stringify({checks: report.checks, passed: report.passed, failures}, null, 2));
process.exitCode = failures.length ? 1 : 0;
