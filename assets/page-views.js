/* Hash links switch the static views; JavaScript adds filters and navigation state. */
(() => {
  const archives = [...document.querySelectorAll('[data-blog-archive]')];
  if (!archives.length) return;
  const homeTitle = document.title;
  const homeLink = document.querySelector('.navbar [data-view="home"]');
  const blogLink = document.querySelector('.navbar [data-view="blog"]');
  const normalize = value => value.normalize('NFKC').toLocaleLowerCase().trim();

  const controllers = archives.map(archive => {
    const query = archive.querySelector('[data-filter="query"]');
    const topic = archive.querySelector('[data-filter="topic"]');
    const sort = archive.querySelector('[data-filter="sort"]');
    const list = archive.querySelector('.post-list');
    const cards = [...list.querySelectorAll('.post-card')];
    const count = archive.querySelector('[data-result-count]');
    const empty = archive.querySelector('.empty-state');
    const english = archive.lang === 'en';
    const searchText = new Map(cards.map(card => [card, normalize(card.dataset.search)]));

    function render(updateURL = true) {
      const words = normalize(query.value).split(/\s+/).filter(Boolean);
      const matching = cards.filter(card =>
        (topic.value === 'all' || card.dataset.category === topic.value) &&
        words.every(word => searchText.get(card).includes(word)));
      matching.sort((a, b) => sort.value === 'series'
        ? Number(a.dataset.number) - Number(b.dataset.number)
        : b.dataset.date.localeCompare(a.dataset.date) || Number(a.dataset.number) - Number(b.dataset.number));
      cards.forEach(card => { card.hidden = true; });
      matching.forEach(card => { list.appendChild(card); card.hidden = false; });
      count.textContent = english
        ? matching.length + (matching.length === 1 ? ' post' : ' posts')
        : matching.length + ' 篇文章';
      empty.hidden = matching.length !== 0;
      if (updateURL) {
        const url = new URL(location.href);
        for (const [key, value] of [
          ['q', query.value.trim()],
          ['topic', topic.value === 'all' ? '' : topic.value],
          ['sort', sort.value === 'newest' ? '' : sort.value]
        ]) value ? url.searchParams.set(key, value) : url.searchParams.delete(key);
        history.replaceState(history.state, '', url);
      }
    }

    function readURL() {
      const params = new URLSearchParams(location.search);
      query.value = params.get('q') || '';
      const selected = params.get('topic');
      topic.value = [...topic.options].some(option => option.value === selected) ? selected : 'all';
      sort.value = params.get('sort') === 'series' ? 'series' : 'newest';
      render(false);
    }

    query.addEventListener('input', () => render());
    topic.addEventListener('change', () => render());
    sort.addEventListener('change', () => render());
    archive.querySelector('[data-reset-filters]').addEventListener('click', () => {
      query.value = '';
      topic.value = 'all';
      render();
      query.focus();
    });
    readURL();
    archive.setAttribute('data-interactive', '');
    return { archive, readURL };
  });

  function syncNavigation() {
    const current = controllers.find(({ archive }) => location.hash === '#' + archive.id);
    for (const [link, active] of [[homeLink, !current], [blogLink, !!current]]) {
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    document.title = current ? 'Blog · Xiaofan Li' : homeTitle;
    document.documentElement.lang = current ? current.archive.lang : 'en';
    // Retain the current archive language when its navigation link is used again.
    if (current) blogLink.setAttribute('href', '#' + current.archive.id);
    if (current) current.readURL();
  }

  window.addEventListener('hashchange', syncNavigation);
  window.addEventListener('popstate', syncNavigation);
  syncNavigation();
})();
