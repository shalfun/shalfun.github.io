/* Hash links switch the static views; JavaScript syncs navigation state. */
(() => {
  const archives = [...document.querySelectorAll('[data-blog-archive]')];
  if (!archives.length) return;
  const homeTitle = document.title;
  const homeLink = document.querySelector('.navbar [data-view="home"]');
  const blogLink = document.querySelector('.navbar [data-view="blog"]');

  function syncNavigation() {
    const current = archives.find(archive => location.hash === '#' + archive.id);
    for (const [link, active] of [[homeLink, !current], [blogLink, !!current]]) {
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    document.title = current ? 'Blog · Xiaofan Li' : homeTitle;
    document.documentElement.lang = current ? current.lang : 'en';
    // Retain the current archive language when its navigation link is used again.
    if (current) blogLink.setAttribute('href', '#' + current.id);
  }

  window.addEventListener('hashchange', syncNavigation);
  window.addEventListener('popstate', syncNavigation);
  syncNavigation();
})();
