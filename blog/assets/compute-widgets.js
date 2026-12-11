(function () {
  'use strict';
  const api = window.ResearchCompute;
  if (!api) return;
  const en = document.documentElement.lang === 'en';
  const t = (english, chinese) => en ? english : chinese;
  const number = n => n.toLocaleString(en ? 'en-US' : 'zh-CN', {maximumFractionDigits: 2});
  document.querySelectorAll('[data-demo="latent-cost"],[data-demo="attention-cost"],[data-demo="fleet-budget"]').forEach(function (demo) {
    const read = name => demo.querySelector('[name="' + name + '"]').valueAsNumber;
    const set = (key, value) => { demo.querySelector('[data-result="' + key + '"]').textContent = value; };
    const show = (key, value) => { demo.querySelector('[data-value="' + key + '"]').textContent = value; };
    const negative = (key, yes) => demo.querySelector('[data-result="' + key + '"]').classList.toggle('is-negative', yes);
    function update() {
      if (demo.dataset.demo === 'latent-cost') {
        const steps = read('steps'), stepMs = read('stepMs'), overheadMs = read('overheadMs');
        const r = api.latent(steps, stepMs, overheadMs);
        show('steps', steps); show('stepMs', stepMs + ' ms'); show('overheadMs', overheadMs + ' ms');
        set('baseline', number(r.baselineMs) + ' ms'); set('latent', number(r.latentMs) + ' ms');
        set('speed', r.speedup.toFixed(2) + '×'); negative('speed', r.speedup < 1);
        set('detail', t(
          steps + ' latent steps cost ' + number(steps * stepMs) + ' ms. Total latent time is ' + number(r.latentMs) + ' ms, including ' + overheadMs + ' ms of additional control overhead.',
          steps + ' 个 latent steps 花费 ' + number(steps * stepMs) + ' ms。加上 ' + overheadMs + ' ms 额外控制开销等，总耗时 ' + number(r.latentMs) + ' ms。'));
      } else if (demo.dataset.demo === 'attention-cost') {
        const share = read('share'), kernel = read('kernel'), overhead = read('overhead');
        const r = api.attention(share, kernel, overhead);
        show('share', share + '%'); show('kernel', kernel + '×'); show('overhead', overhead + '%');
        set('time', r.fraction.toFixed(3) + '×'); set('speed', r.speedup.toFixed(2) + '×');
        set('saving', r.reductionPercent.toFixed(1) + '%'); negative('speed', r.speedup < 1);
        negative('saving', r.reductionPercent < 0);
        const unchanged = (1 - share / 100).toFixed(3), attention = (share / 100 / kernel).toFixed(3);
        set('detail', t(
          unchanged + ' unchanged + ' + attention + ' attention + ' + (overhead / 100).toFixed(3) + ' new overhead = ' + r.fraction.toFixed(3) + ' total time.',
          unchanged + ' 未变化部分 + ' + attention + ' attention + ' + (overhead / 100).toFixed(3) + ' 新开销 = ' + r.fraction.toFixed(3) + ' 总时间。'));
      } else {
        const bar = demo.querySelector('.fleet-bar');
        try {
          const values = {};
          let invalid = false;
          demo.querySelectorAll('input[name],select[name]').forEach(function (input) {
            const value = input.tagName === 'SELECT' ? Number(input.value) : input.valueAsNumber;
            const zeroAllowed = ['peakRps', 'failureReplicas', 'platformGpus', 'zero'].includes(input.name);
            const valid = input.checkValidity() && Number.isFinite(value) && (zeroAllowed ? value >= 0 : value > 0);
            input.setAttribute('aria-invalid', String(!valid));
            if (!valid) invalid = true;
            values[input.name] = value;
          });
          if (invalid) throw new RangeError('Check the input');
          const r = api.fleet(values);
          set('serving', number(r.servingGpus)); set('platform', number(r.platformGpus));
          set('training', number(r.trainingGpus)); set('stranded', number(r.strandedGpus));
          bar.hidden = r.status === 'serving-infeasible';
          ['serving', 'platform', 'training', 'stranded'].forEach(function (key) {
            demo.querySelector('[data-fleet-bar="' + key + '"]').style.width = (r[key + 'Gpus'] / values.totalGpus * 100) + '%';
          });
          negative('status', r.status !== 'ok');
          const boundKeys = ['compute', 'state', 'screened', 'ratio', 'ratioTokens', 'days70'];
          if (r.status !== 'ok') {
            boundKeys.forEach(key => set(key, '—'));
            set('status', r.status === 'serving-infeasible' ? t(
              'Serving and platform reserve require ' + number(r.servingGpus + r.platformGpus) + ' GPUs: a shortfall of ' + number(r.shortfallGpus) + '. This allocation is infeasible.',
              '推理与平台保留共需 ' + number(r.servingGpus + r.platformGpus) + ' 张卡，还缺 ' + number(r.shortfallGpus) + ' 张。该分配不可行。') : t(
              'Serving fits, but the remainder cannot form a TP × PP training group. No training parameter estimate is available.',
              '推理配额可满足，但剩余卡数不足一个 TP × PP 训练组，无法给出训练参数估计。'));
            return;
          }
          [['compute', 'computeParamsB'], ['state', 'stateParamsB'], ['screened', 'screenedParamsB'],
            ['ratio', 'ratioParamsB'], ['ratioTokens', 'ratioTokensB']].forEach(function (pair) {
            set(pair[0], r[pair[1]].toFixed(2) + 'B');
          });
          set('days70', r.days70B.toFixed(2));
          const limited = r.computeParamsB <= r.stateParamsB ? t('compute budget', '计算预算') : t('model-state memory', '模型状态显存');
          set('status', t(
            r.replicas + ' serving replicas; TP ' + values.tp + ' × PP ' + values.pp + ' × DP ' + r.dp + '; ' + r.flops.toExponential(3) + ' useful modeled FLOPs. The fixed-data screen is limited by ' + limited + '.',
            r.replicas + ' 个服务副本；TP ' + values.tp + ' × PP ' + values.pp + ' × DP ' + r.dp + '；有效模型计算预算 ' + r.flops.toExponential(3) + ' FLOPs。固定数据方案先受' + limited + '限制。'));
        } catch (_) {
          demo.querySelectorAll('[data-result]:not([data-result="status"])').forEach(element => { element.textContent = '—'; });
          bar.hidden = true; negative('status', true);
          set('status', t('Enter valid numbers. Rates, time, budgets, TP/PP, and capacity must be positive; percentages must be at most 100. Peak traffic and reserves may be zero.',
            '请输入有效数字。速率、时间、预算、TP/PP 和容量必须为正数，百分比不能超过 100；峰值流量和保留量可以为零。'));
        }
      }
    }
    demo.addEventListener('input', update);
    demo.querySelectorAll('[data-fleet-preset]').forEach(function (button) {
      button.addEventListener('click', function () {
        const values = Object.assign({}, api.defaults);
        values.peakRps = {base: 24, double: 48, full: 96, over: 120}[button.dataset.fleetPreset];
        Object.keys(values).forEach(key => { demo.querySelector('[name="' + key + '"]').value = values[key]; });
        update();
      });
    });
    update();
  });
})();
