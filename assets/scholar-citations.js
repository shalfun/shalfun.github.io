(() => {
  const badge = document.querySelector('[data-scholar-citations]');
  if (!badge) return;

  fetch('assets/gs-citations.json', { cache: 'no-cache' })
    .then(response => {
      if (!response.ok) throw new Error('Citation data unavailable');
      return response.json();
    })
    .then(data => {
      const count = String(data.message).replace(/,/g, '');
      if (!/^\d+$/.test(count)) return;
      const url = new URL(badge.src);
      url.pathname = '/badge/citations-' + count + '-9cf';
      if (badge.src !== url.href) badge.src = url.href;
      badge.alt = 'Google Scholar citations: ' + count;
    })
    .catch(() => {
      // Keep the static count when previewing without a server or connection.
    });
})();
