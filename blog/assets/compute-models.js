/* Transparent arithmetic for the compute notes; no hardware measurements. */
(function (root) {
  'use strict';
  const defaults = Object.freeze({
    totalGpus: 256, replicaGpus: 8, peakRps: 24, replicaRps: 4, margin: 80,
    failureReplicas: 1, platformGpus: 8, tp: 8, pp: 1, days: 30,
    peakTflops: 989, mfu: 40, availability: 90, tokensT: 1,
    workMultiplier: 1, tokensPerParam: 20, stateGib: 40, zero: 1
  });
  function fleet(input) {
    if (input && Object.keys(input).some(key => !Object.prototype.hasOwnProperty.call(defaults, key))) {
      throw new RangeError('Unknown input');
    }
    const v = Object.assign({}, defaults, input);
    const integers = ['totalGpus', 'replicaGpus', 'failureReplicas', 'platformGpus', 'tp', 'pp', 'zero'];
    const nonnegative = ['peakRps', 'failureReplicas', 'platformGpus', 'zero'];
    Object.keys(defaults).forEach(function (key) {
      const n = v[key];
      if (typeof n !== 'number' || !Number.isFinite(n) ||
          (nonnegative.includes(key) ? n < 0 : n <= 0) ||
          (integers.includes(key) && !Number.isSafeInteger(n))) {
        throw new RangeError('Invalid input: ' + key);
      }
    });
    if (v.margin > 100 || v.mfu > 100 || v.availability > 100 ||
        v.zero > 3 || v.workMultiplier < 1) throw new RangeError('Input outside supported range');
    const capacity = v.margin / 100 * v.replicaRps;
    if (!Number.isFinite(capacity) || capacity <= 0) throw new RangeError('Capacity outside numeric range');
    const replicas = v.peakRps === 0 ? 0 : Math.ceil(v.peakRps / capacity) + v.failureReplicas;
    const servingGpus = replicas * v.replicaGpus;
    const residual = v.totalGpus - servingGpus - v.platformGpus;
    const group = v.tp * v.pp;
    if (![replicas, servingGpus, residual, group].every(Number.isSafeInteger)) {
      throw new RangeError('Device count outside exact numeric range');
    }
    const trainingGpus = residual >= 0 ? Math.floor(residual / group) * group : 0;
    const result = {
      status: residual < 0 ? 'serving-infeasible' : trainingGpus === 0 ? 'no-training-group' : 'ok',
      replicas: replicas, servingGpus: servingGpus, platformGpus: v.platformGpus,
      trainingGpus: trainingGpus, strandedGpus: residual >= 0 ? residual - trainingGpus : 0,
      shortfallGpus: Math.max(0, -residual), dp: trainingGpus / group,
      flops: 0, computeParamsB: null, stateParamsB: null, screenedParamsB: null,
      ratioParamsB: null, ratioTokensB: null, days70B: null
    };
    if (result.status !== 'ok') return result;
    const rate = trainingGpus * v.peakTflops * 1e12 * v.mfu / 100 * v.availability / 100;
    if (!Number.isFinite(rate) || rate <= 0) throw new RangeError('Compute rate outside numeric range');
    const flops = rate * v.days * 86400;
    const stateBytes = [16, 4 + 12 / result.dp, 2 + 14 / result.dp, 16 / result.dp][v.zero];
    const stateParams = v.stateGib * Math.pow(2, 30) * group / stateBytes;
    const computeParams = flops / (6 * v.workMultiplier * v.tokensT * 1e12);
    const ratioParams = Math.min(stateParams, Math.sqrt(flops / (6 * v.workMultiplier * v.tokensPerParam)));
    Object.assign(result, {
      flops: flops, computeParamsB: computeParams / 1e9, stateParamsB: stateParams / 1e9,
      screenedParamsB: Math.min(computeParams, stateParams) / 1e9,
      ratioParamsB: ratioParams / 1e9, ratioTokensB: ratioParams * v.tokensPerParam / 1e9,
      days70B: 6 * v.workMultiplier * 70e9 * v.tokensT * 1e12 / rate / 86400
    });
    if (['flops', 'computeParamsB', 'stateParamsB', 'screenedParamsB', 'ratioParamsB', 'ratioTokensB', 'days70B']
      .some(key => !Number.isFinite(result[key]) || result[key] <= 0)) {
      throw new RangeError('Result outside numeric range');
    }
    return result;
  }
  function latent(steps, stepMs, overheadMs) {
    const baselineMs = 200 + 100 * 10 + 20 * 10;
    const latentMs = 200 + steps * stepMs + 20 * 10 + overheadMs;
    return {baselineMs: baselineMs, latentMs: latentMs, speedup: baselineMs / latentMs};
  }
  function attention(sharePercent, kernelSpeedup, overheadPercent) {
    const fraction = 1 - sharePercent / 100 + sharePercent / 100 / kernelSpeedup + overheadPercent / 100;
    return {fraction: fraction, speedup: 1 / fraction, reductionPercent: (1 - fraction) * 100};
  }
  const api = Object.freeze({defaults: defaults, fleet: fleet, latent: latent, attention: attention});
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.ResearchCompute = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
