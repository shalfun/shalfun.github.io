(function () {
  'use strict';
  const api = window.ResearchRL;
  if (!api) return;
  const en = document.documentElement.lang === 'en';
  const t = (english, chinese) => en ? english : chinese;
  const seconds = n => n.toLocaleString(en ? 'en-US' : 'zh-CN', {maximumFractionDigits: 1}) + ' s';
  document.querySelectorAll('[data-demo="rl-fleet"]').forEach(function (demo) {
    const set = (key, value) => { demo.querySelector('[data-result="' + key + '"]').textContent = value; };
    const show = (key, value) => { demo.querySelector('[data-value="' + key + '"]').textContent = value; };
    function update() {
      const values = {};
      demo.querySelectorAll('input[name]').forEach(input => { values[input.name] = input.valueAsNumber; });
      const r = api.calculate(values);
      show('rolloutGpus', r.rolloutGpus + ' / 64'); show('beta', values.beta.toFixed(2));
      show('discardPct', values.discardPct + '%'); show('colocateOverhead', seconds(values.colocateOverhead));
      show('splitOverhead', seconds(values.splitOverhead));
      set('colocate', seconds(r.colocateSeconds)); set('split', seconds(r.cycleSeconds)); set('speed', r.speedup.toFixed(2) + '×');
      demo.querySelector('[data-result="speed"]').classList.toggle('is-negative', r.speedup < 1);
      set('allocation', t(r.rolloutGpus + ' rollout GPUs · ' + r.learnerGpus + ' learner GPUs',
        r.rolloutGpus + ' 张 rollout · ' + r.learnerGpus + ' 张 learner'));
      demo.querySelector('[data-rl-bar="rollout"]').style.width = (r.rolloutGpus / api.fleet.gpus * 100) + '%';
      demo.querySelector('[data-rl-bar="learner"]').style.width = (r.learnerGpus / api.fleet.gpus * 100) + '%';
      set('detail', t('Split phases: rollout ' + seconds(r.rolloutSeconds) + ', learner ' + seconds(r.learnerSeconds) +
        '. First batch: ' + seconds(r.firstBatchSeconds) + '. Later cadence: ' + seconds(r.cycleSeconds) + '.',
        '分卡后：rollout ' + seconds(r.rolloutSeconds) + '，learner ' + seconds(r.learnerSeconds) +
        '。首个 batch ' + seconds(r.firstBatchSeconds) + '；后续节拍 ' + seconds(r.cycleSeconds) + '。'));
      set('best', t('Fastest of the seven allowed splits in this model: ' + r.bestRolloutGpus + ' rollout / ' +
        (api.fleet.gpus - r.bestRolloutGpus) + ' learner, ' + seconds(r.bestCycleSeconds) + ' per retained batch.',
        '本模型七种合法分配中最快：' + r.bestRolloutGpus + ' 张 rollout / ' + (api.fleet.gpus - r.bestRolloutGpus) +
        ' 张 learner，每个 retained batch ' + seconds(r.bestCycleSeconds) + '。'));
    }
    demo.addEventListener('input', update);
    demo.querySelectorAll('[data-rl-preset]').forEach(function (button) {
      button.addEventListener('click', function () {
        const values = Object.assign({}, api.defaults);
        if (button.dataset.rlPreset === 'sublinear') { values.beta = 0.5; values.rolloutGpus = 48; }
        if (button.dataset.rlPreset === 'discard') values.discardPct = 25;
        Object.keys(values).forEach(key => { demo.querySelector('[name="' + key + '"]').value = values[key]; });
        update();
      });
    });
    update();
  });
})();
