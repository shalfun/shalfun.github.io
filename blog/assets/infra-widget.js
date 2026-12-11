(function () {
  'use strict';
  const api = window.ResearchInfra;
  if (!api) return;
  const en = document.documentElement.lang === 'en';
  const t = (a, b) => en ? a : b;
  const percent = value => (value * 100).toFixed(1) + '%';
  document.querySelectorAll('[data-demo="infra-mfu"]').forEach(function (demo) {
    const set = (key, value) => { demo.querySelector('[data-result="' + key + '"]').textContent = value; };
    function update() {
      const input = {};
      demo.querySelectorAll('input[name]').forEach(el => { input[el.name] = el.valueAsNumber; });
      const r = api.calculate(input);
      demo.querySelector('[data-value="workTf"]').textContent = r.workTf + ' TFLOP';
      demo.querySelector('[data-value="elapsedMs"]').textContent = r.elapsedMs + ' ms';
      set('denseMfu', percent(r.denseMfu)); set('sparseMfu', percent(r.sparseMfu));
      set('speed', r.speedup.toFixed(2) + '×'); set('sparseTime', r.elapsedMs + ' ms');
      demo.querySelector('[data-result="speed"]').classList.toggle('is-negative', r.speedup < 1);
      demo.querySelector('[data-infra-bar="sparse"]').style.width = (r.elapsedMs / 400 * 100) + '%';
      set('accounting', t('Using the unexecuted dense work would report ' + percent(r.denseEquivalent) +
        ' instead of the sparse model’s ' + percent(r.sparseMfu) + '. That is dense-equivalent accounting, not MFU.',
        '若计入没有执行的稠密工作，会得到 ' + percent(r.denseEquivalent) + '，而稀疏模型的实际口径是 ' +
        percent(r.sparseMfu) + '。前者是 dense-equivalent 口径，不能当作 MFU。'));
      let meaning;
      if (r.speedup > 1 && r.sparseMfu < r.denseMfu) {
        meaning = t('This sparse step is faster even though its MFU is lower. Compare time at matched usefulness and quality.',
          '这次稀疏 step 更快，MFU 却更低。应在同等有效工作与质量要求下比较耗时。');
      } else if (r.speedup < 1) {
        meaning = t('Fewer FLOPs have not become less time. Profile the exposed work and traffic before claiming a speedup.',
          'FLOPs 减少尚未转成耗时下降。需要检查暴露的工作与流量，才能判断优化收益。');
      } else {
        meaning = t('Read wall time and model-work utilization together; neither percentage establishes model quality.',
          '同时看 wall time 与模型算力利用率；这些百分比本身都不能证明模型质量。');
      }
      set('meaning', meaning);
    }
    demo.addEventListener('input', update);
    demo.querySelectorAll('[data-infra-preset]').forEach(button => {
      button.addEventListener('click', function () {
        const v = Object.assign({}, api.defaults);
        if (button.dataset.infraPreset === 'overhead') v.elapsedMs = 350;
        if (button.dataset.infraPreset === 'optimized') v.elapsedMs = 80;
        Object.keys(v).forEach(key => { demo.querySelector('[name="' + key + '"]').value = v[key]; });
        update();
      });
    });
    update();
  });
})();
