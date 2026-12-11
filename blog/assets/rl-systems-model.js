/* Fixed-fleet teaching arithmetic. Inputs are assumptions, never benchmark data. */
(function (root) {
  'use strict';
  const defaults = Object.freeze({rolloutGpus: 40, beta: 1, discardPct: 0, colocateOverhead: 12, splitOverhead: 8});
  const fleet = Object.freeze({gpus: 64, group: 8, rolloutSeconds: 120, learnerSeconds: 60});
  function calculate(input) {
    if (input && Object.keys(input).some(key => !Object.prototype.hasOwnProperty.call(defaults, key))) {
      throw new RangeError('Unknown input');
    }
    const v = Object.assign({}, defaults, input);
    Object.keys(defaults).forEach(function (key) {
      if (typeof v[key] !== 'number' || !Number.isFinite(v[key])) throw new RangeError('Invalid input: ' + key);
    });
    if (v.rolloutGpus < fleet.group || v.rolloutGpus > fleet.gpus - fleet.group ||
        v.rolloutGpus % fleet.group !== 0 || v.beta < 0 || v.beta > 1 ||
        v.discardPct < 0 || v.discardPct >= 100 || v.colocateOverhead < 0 || v.splitOverhead < 0) {
      throw new RangeError('Input outside supported range');
    }
    function phases(rolloutGpus) {
      const rollout = fleet.rolloutSeconds * Math.pow(fleet.gpus / rolloutGpus, v.beta) / (1 - v.discardPct / 100);
      const learner = fleet.learnerSeconds * Math.pow(fleet.gpus / (fleet.gpus - rolloutGpus), v.beta);
      return {rolloutSeconds: rollout, learnerSeconds: learner, cycleSeconds: Math.max(rollout, learner) + v.splitOverhead};
    }
    const p = phases(v.rolloutGpus);
    const colocateSeconds = fleet.rolloutSeconds + fleet.learnerSeconds + v.colocateOverhead;
    let best = null;
    for (let g = fleet.group; g < fleet.gpus; g += fleet.group) {
      const candidate = phases(g);
      if (!best || candidate.cycleSeconds < best.cycleSeconds) best = {rolloutGpus: g, cycleSeconds: candidate.cycleSeconds};
    }
    const result = Object.assign({}, p, {
      colocateSeconds: colocateSeconds,
      firstBatchSeconds: p.rolloutSeconds + p.learnerSeconds + v.splitOverhead,
      speedup: colocateSeconds / p.cycleSeconds,
      rolloutGpus: v.rolloutGpus,
      learnerGpus: fleet.gpus - v.rolloutGpus,
      bestRolloutGpus: best.rolloutGpus,
      bestCycleSeconds: best.cycleSeconds
    });
    if (!Object.values(result).every(Number.isFinite)) throw new RangeError('Result outside numeric range');
    return result;
  }
  const api = Object.freeze({defaults: defaults, fleet: fleet, calculate: calculate});
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.ResearchRL = api;
})(typeof window !== 'undefined' ? window : null);
