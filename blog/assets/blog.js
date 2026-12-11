/* Static content stays readable with JavaScript disabled. */
(() => {
  const $$ = (s, root = document) => [...root.querySelectorAll(s)];
  const en = document.documentElement.lang === 'en';
  const t = (english, chinese) => en ? english : chinese;
  $$('.language-switch a').forEach(link => {
    if (location.hash) link.hash = location.hash;
  });
  window.addEventListener('hashchange', () => $$('.language-switch a').forEach(link => { link.hash = location.hash; }));
  const query = document.querySelector('#blog-query');
  if (query) {
    const list = document.querySelector('.post-list');
    const cards = $$('.post-card', list);
    const topic = document.querySelector('#blog-topic');
    const sort = document.querySelector('#blog-sort');
    const normalize = value => value.normalize('NFKC').toLocaleLowerCase().trim();
    function render(updateURL = true) {
      const words = normalize(query.value).split(/\s+/).filter(Boolean);
      const matching = cards.filter(card =>
        (topic.value === 'all' || card.dataset.category === topic.value) &&
        words.every(word => normalize(card.dataset.search).includes(word)));
      matching.sort((a, b) => sort.value === 'series'
        ? Number(a.dataset.number) - Number(b.dataset.number)
        : b.dataset.date.localeCompare(a.dataset.date) || Number(a.dataset.number) - Number(b.dataset.number));
      cards.forEach(card => { card.hidden = true; });
      matching.forEach(card => { list.appendChild(card); card.hidden = false; });
      document.querySelector('#result-count').textContent = t(
        matching.length + (matching.length === 1 ? ' post' : ' posts'),
        matching.length + ' 篇文章');
      document.querySelector('#empty-state').hidden = matching.length !== 0;
      if (updateURL) {
        const url = new URL(location.href);
        for (const [key, value] of [
          ['q', query.value.trim()],
          ['topic', topic.value === 'all' ? '' : topic.value],
          ['sort', sort.value === 'newest' ? '' : sort.value]
        ]) value ? url.searchParams.set(key, value) : url.searchParams.delete(key);
        history.replaceState(null, '', url);
      }
    }
    function readURL() {
      const params = new URLSearchParams(location.search);
      query.value = params.get('q') || '';
      topic.value = [...topic.options].some(option => option.value === params.get('topic'))
        ? params.get('topic') : 'all';
      sort.value = ['series', 'newest'].includes(params.get('sort'))
        ? params.get('sort') : 'newest';
      render(false);
    }
    topic.addEventListener('change', () => render());
    query.addEventListener('input', () => render());
    sort.addEventListener('change', () => render());
    document.querySelector('#reset-filters').addEventListener('click', () => {
      topic.value = 'all'; query.value = ''; render(); query.focus();
    });
    window.addEventListener('popstate', readURL);
    readURL();
  }

  // Local KaTeX assets: formulas do not depend on a CDN.
  $$('.math-block').forEach(node => {
    if (window.katex) window.katex.render(node.textContent, node, {displayMode: true, throwOnError: false, strict: 'ignore', trust: false});
  });

  const progress = document.querySelector('.reading-progress > span');
  if (progress) {
    const headings = $$('.prose h2[id]');
    const links = $$('.article-toc a[href^="#"]');
    let scheduled = false;
    function update() {
      scheduled = false;
      const total = document.documentElement.scrollHeight - innerHeight;
      progress.style.width = `${total > 0 ? Math.max(0, Math.min(100, scrollY / total * 100)) : 100}%`;
      let current = headings[0]?.id;
      headings.forEach(h => { if (h.getBoundingClientRect().top <= 160) current = h.id; });
      links.forEach(link => link.setAttribute('aria-current', String(decodeURIComponent(link.hash.slice(1)) === current)));
    }
    window.addEventListener('scroll', () => { if (!scheduled) { scheduled = true; requestAnimationFrame(update); } }, {passive: true});
    window.addEventListener('resize', update); update();
  }

  if (navigator.clipboard && window.isSecureContext) $$('.prose pre').forEach(pre => {
    const code = pre.querySelector('code'); if (!code) return;
    const button = document.createElement('button'); button.type = 'button'; button.className = 'copy-code'; button.textContent = t('Copy','复制'); button.setAttribute('aria-label', t('Copy code','复制代码'));
    button.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(code.textContent); button.textContent = t('Copied','已复制'); }
      catch { button.textContent = t('Select to copy','请手动选择复制'); }
      setTimeout(() => { button.textContent = t('Copy','复制'); }, 1800);
    }); pre.appendChild(button);
  });

  const percent = value => `${(100 * value).toFixed(1)}%`;
  $$('[data-demo]').forEach(demo => {
    const get = name => Number(demo.querySelector(`[name="${name}"]`).value);
    const set = (key, value) => { demo.querySelector(`[data-result="${key}"]`).textContent = value; };
    const value = (key, val) => { demo.querySelector(`[data-value="${key}"]`).textContent = val; };
    function update() {
      if (demo.dataset.demo === 'speculation') {
        const alpha = get('alpha') / 100, gamma = get('gamma'), c = get('cost') / 100, v = get('verify') / 100;
        let length = 1; for (let i = 1; i <= gamma; i++) length += alpha ** i;
        const time = v + gamma * c, speed = length / time, max = Math.max(length, time);
        value('alpha', `${get('alpha')}%`); value('gamma', gamma); value('cost', c.toFixed(2)); value('verify', v.toFixed(2));
        set('speed', `${speed.toFixed(2)}×`);
        demo.querySelector('[data-result="speed"]').classList.toggle('is-negative', speed < 1);
        set('explanation', t(`Each round commits ${length.toFixed(2)} tokens on average and costs ${time.toFixed(2)} time units. ${speed < 1 ? 'Speculation is slower with these settings.' : 'Verification amortizes the cost of sequential decoding.'}`, `每轮平均提交 ${length.toFixed(2)} 个 token，花费 ${time.toFixed(2)} 个时间单位。${speed < 1 ? '这组参数下，投机会更慢。' : '优势来自用一次验证摊薄逐 token 的成本。'}`));
        for (const [key, timeValue] of [['baseline', length], ['spec', time]]) { demo.querySelector(`[data-bar="${key}"]`).style.width = `${timeValue / max * 100}%`; demo.querySelector(`[data-label="${key}"]`).textContent = timeValue.toFixed(2); }
      } else if (demo.dataset.demo === 'signal') {
        const p = get('p') / 100, g = get('g'), mixed = 1 - p ** g - (1 - p) ** g;
        value('p', `${get('p')}%`); value('g', g); set('mixed', percent(mixed)); set('dead', percent(1 - mixed)); set('per100', (100 / g * mixed).toFixed(1));
        const grid = demo.querySelector('.signal-grid'); grid.replaceChildren();
        for (let i = 0; i < 16; i++) {
          const group = document.createElement('span'); group.className = 'signal-group';
          let successes = 0;
          for (let j = 0; j < g; j++) { const token = document.createElement('i'); const pseudo = ((Math.sin((i * 17 + j + 3) * 12.9898) * 43758.5453) % 1 + 1) % 1; if (pseudo < p) { token.className = 'success'; successes++; } group.appendChild(token); }
          if (successes === 0 || successes === g) group.classList.add('dead'); grid.appendChild(group);
        }
      } else if (demo.dataset.demo === 'compute') {
        const p = get('p') / 100, n = get('n'), q = get('q') / 100, oracle = 1 - (1 - p) ** n;
        value('p', `${get('p')}%`); value('n', n); value('q', `${get('q')}%`); set('oracle', percent(oracle)); set('selected', percent(oracle * q)); set('marginal', percent(p * (1 - p) ** n));
      } else if (demo.dataset.demo === 'architecture') {
        const total = get('total'), active = get('active'), bytes = get('bytes'), requests = get('requests'), kv = get('kv');
        const weights = total * bytes, cache = requests * kv, memory = weights + cache;
        const gb = n => `${Number(n.toFixed(2))} GB`;
        value('total', `${total}B`); value('active', `${active}B`); value('bytes', bytes); value('requests', requests); value('kv', `${kv.toFixed(2)} GB`);
        set('weights', gb(weights)); set('cache', gb(cache)); set('memory', gb(memory));
        demo.querySelector('[data-bar="weights"]').style.width = `${weights / memory * 100}%`;
        demo.querySelector('[data-bar="cache"]').style.width = `${cache / memory * 100}%`;
        set('detail', t(`The active parameter fraction is ${percent(active / total)}. Changing it alone does not reduce resident weight storage in this toy.`, `激活参数占比为 ${percent(active / total)}。在本示意中，只改变它不会减少常驻权重存储。`));
      } else if (demo.dataset.demo === 'population') {
        const rock = get('rock') / 100, paper = (1 - rock) / 2, scissors = paper;
        const replies = [scissors - paper, rock - scissors, paper - rock];
        const best = Math.max(...replies), exploit = best < 1e-12 ? 0 : best;
        const names = en ? ['rock', 'paper', 'scissors'] : ['石头', '布', '剪刀'];
        const response = exploit === 0 ? t('any action (tie)', '任意动作（相同收益）') : names[replies.indexOf(best)];
        const signed = n => Math.abs(n) < 1e-12 ? '0.00' : `${n > 0 ? '+' : '−'}${Math.abs(n).toFixed(2)}`;
        value('rock', percent(rock)); set('fixed', signed(rock - paper)); set('worst', signed(-exploit)); set('exploitability', exploit.toFixed(2));
        set('detail', t(`Our mixture: rock ${percent(rock)}, paper ${percent(paper)}, scissors ${percent(scissors)}. Opponent best response: ${response}.`, `我们的混合：石头 ${percent(rock)}，布 ${percent(paper)}，剪刀 ${percent(scissors)}。对手最优回应：${response}。`));
      } else if (demo.dataset.demo === 'loops') {
        const passes = get('passes'), length = get('length') / 100, visits = 16 + 16 * passes, token = visits / 32;
        value('passes', passes); value('length', `${get('length')}%`);
        set('weights', percent(32 / visits)); set('token', `${token.toFixed(2)}×`); set('work', `${(token * length).toFixed(2)}×`);
        set('detail', t(`32 unique layers execute ${visits} layer visits per token. To reduce total decode layer work versus one pass, output length must fall below ${percent(1 / token)} of that baseline.`, `32 个唯一层，每 token 执行 ${visits} 次层计算。相对一遍 baseline，总 decode 层工作量要下降，输出长度需低于它的 ${percent(1 / token)}。`));
      } else if (demo.dataset.demo === 'round-cost') {
        const accepted = get('accepted'), draft = get('draft'), verify = get('verify'), overhead = get('overhead'), round = draft + verify + overhead, speed = accepted / round;
        value('accepted', accepted.toFixed(1)); value('draft', draft.toFixed(2)); value('verify', verify.toFixed(2)); value('overhead', overhead.toFixed(2));
        set('round', round.toFixed(2)); set('tpot', (round / accepted).toFixed(3)); set('speed', `${speed.toFixed(2)}×`);
        demo.querySelector('[data-result="speed"]').classList.toggle('is-negative', speed < 1);
        const relation = Math.abs(speed - 1) < 1e-10 ? t('matches', '相同') : speed > 1 ? t('is faster than', '更快') : t('is slower than', '更慢');
        set('detail', t(`${accepted.toFixed(1)} committed tokens divide a ${round.toFixed(2)}-unit round. This operating point ${relation} the normalized AR baseline.`, `${accepted.toFixed(1)} 个提交 token 分摊 ${round.toFixed(2)} 单位的轮次耗时。这组参数与归一化 AR baseline 比较：${relation}。`));
      } else if (demo.dataset.demo === 'selection') {
        const n = get('n'), f = get('f') / 100, any = -Math.expm1(n * Math.log1p(-f));
        value('n', n); value('f', percent(f)); set('any', percent(any)); set('expected', (n * f).toFixed(2));
        demo.querySelector('[data-bar="any"]').style.width = `${any * 100}%`;
      }
    }
    if (['speculation','signal','compute','architecture','population','selection','loops','round-cost'].includes(demo.dataset.demo)) { demo.addEventListener('input', update); update(); }
    if (demo.dataset.demo === 'round-cost') $$('[data-round]', demo).forEach(button => button.addEventListener('click', () => {
      const values = button.dataset.round === 'cheap' ? {accepted: 5, draft: 0.3, verify: 1, overhead: 0.2} : {accepted: 8, draft: 0.8, verify: 1.8, overhead: 0.2};
      Object.entries(values).forEach(([key, val]) => { demo.querySelector(`[name="${key}"]`).value = val; });
      update();
    }));
    if (demo.dataset.demo === 'population') $$('[data-mixture]', demo).forEach(button => button.addEventListener('click', () => {
      demo.querySelector('[name="rock"]').value = button.dataset.mixture === 'uniform' ? 100 / 3 : 100;
      update();
    }));
    if (demo.dataset.demo === 'fusion') {
      const modes = en ? {
        adapter: ['Image encoder', 'Projector + language model', 'Text', 'Visual representations enter the language model for reasoning. Joint training depends on the training stages: an encoder does not rule out end-to-end optimization. Image input alone does not establish image-generation ability.'],
        tokens: ['Text / image tokens', 'Shared autoregressive backbone', 'Text / image tokens', 'Discrete representations share a sequence and a next-token objective. Tradeoffs include image-tokenizer information loss, sequence length, logit scales, and optimization stability. Chameleon provides public evidence for this approach.'],
        objectives: ['Text tokens / image latents', 'Shared Transformer', 'CE / diffusion denoising', 'A shared backbone can preserve different output distributions and objectives. Transfusion uses language modeling for text and diffusion for continuous image representations. Native multimodality does not require every modality to become discrete tokens.']
      } : {
        adapter: ['图像编码器', '投影 + 语言模型', '文本', '视觉表示进入语言模型后参与推理。是否原生联合训练，需要查看训练阶段；有编码器并不意味着没有端到端训练。仅有图像输入，也不能推出模型能够生成图像。'],
        tokens: ['文本 / 图像 token', '共享自回归骨干', '文本 / 图像 token', '离散表示让不同模态进入同一序列并使用 next-token 目标。代价是图像 tokenizer 的信息损失、序列长度，以及不同模态 logit 尺度与优化稳定性。Chameleon 给出了这条路径的公开证据。'],
        objectives: ['文本 token / 图像 latent', '共享 Transformer', 'CE / 扩散去噪', '骨干可以共享，输出分布和训练目标仍可不同。Transfusion 对文本做语言建模，对连续图像表示做扩散；这避免把“原生”误等同于“所有东西必须变成离散 token”。']
      };
      const buttons = $$('[role="tab"]', demo);
      function activate(button) { buttons.forEach(b => { b.setAttribute('aria-selected', String(b === button)); b.tabIndex = b === button ? 0 : -1; }); const entry = modes[button.dataset.mode]; ['input','core','output'].forEach((key, i) => { demo.querySelector(`[data-part="${key}"]`).textContent = entry[i]; }); set('detail', entry[3]); demo.querySelector('[role="tabpanel"]').setAttribute('aria-labelledby',button.id); }
      buttons.forEach((button, index) => { button.addEventListener('click', () => activate(button)); button.addEventListener('keydown', event => { if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return; event.preventDefault(); const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1 : (index + (event.key === 'ArrowRight' ? 1 : -1) + buttons.length) % buttons.length; activate(buttons[next]); buttons[next].focus(); }); });
    }
    if (demo.dataset.demo === 'memory') {
      const messages = en ? {
        first: ['Incorrect: within budget.', 'The first summary kept 100,000 and lost the correction. The information was stored, but the state is stale.'],
        latest: ['Insufficient information: budget unknown.', 'The last two messages contain only a quote and a question. A recent window retains new messages but loses the still-valid budget constraint.'],
        versioned: ['Correct: 20,000 over budget.', 'Active record: project A / budget 60,000 / user correction at 10:30 / supersedes 09:00. Compare the 80,000 quote to the current constraint; retain the old value in the audit trail.']
      } : {
        first: ['错误：没有超预算。', '首次摘要保留了 10 万，却丢失了后续修正。信息被存下来了，状态却过期了。'],
        latest: ['信息不足：无法确认预算。', '最近两条消息只包含报价和问题。局部窗口保留了新消息，却没有保留仍然有效的预算约束。'],
        versioned: ['正确：超预算 2 万。', '有效记录：项目 A / 预算 6 万 / 用户 10:30 修正 / supersedes 09:00。报价 8 万与有效约束比较；旧值仍有审计链。']
      };
      $$('[data-mode]', demo).forEach(button => button.addEventListener('click', () => { $$('[data-mode]', demo).forEach(b => b.setAttribute('aria-pressed',String(b === button))); const [answer, reason] = messages[button.dataset.mode]; set('answer',answer); set('reason',reason); demo.querySelector('.memory-output').classList.toggle('bad',button.dataset.mode !== 'versioned'); }));
    }
  });
})();
