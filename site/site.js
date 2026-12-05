const menu = document.querySelector('.menu-toggle');
const navigation = document.querySelector('nav');
function closeMenu() {
  menu.setAttribute('aria-expanded', 'false');
  navigation.classList.remove('is-open');
}
menu.addEventListener('click', () => {
  const isOpen = navigation.classList.toggle('is-open');
  menu.setAttribute('aria-expanded', String(isOpen));
});
navigation.addEventListener('click', closeMenu);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && navigation.classList.contains('is-open')) {
    closeMenu();
    menu.focus();
  }
});
document.addEventListener('click', (event) => {
  if (!event.target.closest('.site-header')) closeMenu();
});

const search = document.querySelector('#pub-search');
if (search) {
  const year = document.querySelector('#pub-year');
  const entries = [...document.querySelectorAll('.entry')];
  const count = document.querySelector('.result-count');
  const empty = document.querySelector('#empty');
  function filter() {
    const terms = search.value.toLowerCase().trim().split(/\s+/);
    let matches = 0;
    for (const entry of entries) {
      const text = entry.textContent.toLowerCase();
      entry.hidden = (year.value && entry.dataset.year !== year.value) || !terms.every(term => text.includes(term));
      if (!entry.hidden) matches++;
    }
    count.textContent = matches + (matches === 1 ? ' publication' : ' publications');
    empty.hidden = matches > 0;
  }
  search.addEventListener('input', filter);
  year.addEventListener('change', filter);
  document.querySelector('#reset-search').addEventListener('click', () => {
    search.value = '';
    year.value = '';
    filter();
    search.focus();
  });
  filter();
}
