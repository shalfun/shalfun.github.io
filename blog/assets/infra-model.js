/* Hypothetical work/time accounting, not a hardware performance prediction. */
(function (root) {
  'use strict';
  const baseline = Object.freeze({workTf: 100, elapsedMs: 250, peakTflops: 1000});
  const defaults = Object.freeze({workTf: 25, elapsedMs: 100});
  function calculate(input) {
    if (input !== undefined && (input === null || typeof input !== 'object' || Array.isArray(input))) {
      throw new RangeError('Expected named inputs');
    }
    if (input && Object.keys(input).some(key => !Object.prototype.hasOwnProperty.call(defaults, key))) {
      throw new RangeError('Unknown input');
    }
    const v = Object.assign({}, defaults, input);
    if (!Object.values(v).every(value => typeof value === 'number' && Number.isFinite(value)) ||
        v.workTf < 10 || v.workTf > 80 || v.elapsedMs < 80 || v.elapsedMs > 400) {
      throw new RangeError('Input outside the illustration range');
    }
    return {
      denseMfu: baseline.workTf / (baseline.elapsedMs / 1000 * baseline.peakTflops),
      sparseMfu: v.workTf / (v.elapsedMs / 1000 * baseline.peakTflops),
      speedup: baseline.elapsedMs / v.elapsedMs,
      denseEquivalent: baseline.workTf / (v.elapsedMs / 1000 * baseline.peakTflops),
      workTf: v.workTf,
      elapsedMs: v.elapsedMs
    };
  }
  const api = Object.freeze({baseline: baseline, defaults: defaults, calculate: calculate});
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.ResearchInfra = api;
})(typeof window !== 'undefined' ? window : null);
