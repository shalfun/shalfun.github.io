/* Progressive enhancements shared by static pages. */
document.documentElement.classList.add('js');
document.querySelectorAll('a[href^="#"]').forEach(link => {
  link.addEventListener('click', () => {
    const target = document.getElementById(decodeURIComponent(link.hash.slice(1)));
    if (target && link.classList.contains('skip-link')) {
      target.setAttribute('tabindex', '-1');
      target.focus({preventScroll: true});
    }
  });
});
const citationCount = document.querySelector('[data-citation-count]');
if (citationCount) fetch('assets/gs-citations.json').then(r => r.ok ? r.json() : Promise.reject()).then(data => {
  const count = Number(String(data.message).replace(/,/g, ''));
  if (Number.isFinite(count) && count >= 0) citationCount.textContent = `${count.toLocaleString('en-US')} citations`;
}).catch(() => {});
