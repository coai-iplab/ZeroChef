// ZeroChef project page. Behaviours adapted from the EgoStream project page (MIT):
// mobile navigation, smooth "back to top", reveal on scroll, copy-to-clipboard for the BibTeX.

const navToggle = document.querySelector('.nav-toggle');
const navLinks = document.querySelector('.nav-links');

function closeNav() {
  navLinks?.classList.remove('open');
  navToggle?.setAttribute('aria-expanded', 'false');
}

navToggle?.addEventListener('click', () => {
  const isOpen = navLinks?.classList.toggle('open') ?? false;
  navToggle.setAttribute('aria-expanded', String(isOpen));
});

document.querySelectorAll('.nav-links a').forEach((link) => {
  link.addEventListener('click', closeNav);
});

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && navLinks?.classList.contains('open')) {
    closeNav();
    navToggle?.focus();
  }
});

document.addEventListener('click', (event) => {
  if (!navLinks?.classList.contains('open')) return;
  if (navLinks.contains(event.target) || navToggle?.contains(event.target)) return;
  closeNav();
});

document.querySelectorAll('[data-scroll-top]').forEach((link) => {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    window.scrollTo({ top: 0, behavior: 'smooth' });
    history.replaceState(null, '', window.location.pathname + window.location.search);
  });
});

const revealItems = document.querySelectorAll('.reveal');

if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add('visible');
      observer.unobserve(entry.target);
    });
  }, { threshold: 0.14 });

  revealItems.forEach((item) => observer.observe(item));

  // Mark the navigation link of the section currently on screen.
  const sectionLinks = new Map();
  document.querySelectorAll('.nav-links a[href^="#"]').forEach((link) => {
    const section = document.getElementById(link.getAttribute('href').slice(1));
    if (section) sectionLinks.set(section, link);
  });

  const spy = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      sectionLinks.forEach((link) => link.removeAttribute('aria-current'));
      sectionLinks.get(entry.target)?.setAttribute('aria-current', 'true');
    });
  }, { rootMargin: '-45% 0px -50% 0px' });

  sectionLinks.forEach((link, section) => spy.observe(section));
} else {
  revealItems.forEach((item) => item.classList.add('visible'));
}

function copyWithSelection(text) {
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.opacity = '0';
  document.body.appendChild(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch (error) {
    ok = false;
  }
  document.body.removeChild(area);
  return ok;
}

document.querySelectorAll('[data-copy]').forEach((button) => {
  const label = button.textContent;
  const status = button.parentElement?.querySelector('.copy-status');

  button.addEventListener('click', async () => {
    const target = document.querySelector(button.dataset.copy);
    if (!target) return;
    const text = target.textContent;
    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch (error) {
      copied = copyWithSelection(text);
    }
    if (copied) {
      button.textContent = 'Copied';
      if (status) status.textContent = 'BibTeX copied to the clipboard.';
      setTimeout(() => {
        button.textContent = label;
        if (status) status.textContent = '';
      }, 1800);
    } else {
      window.getSelection()?.selectAllChildren(target);
      if (status) status.textContent = 'Press Ctrl+C or Cmd+C to copy the selected BibTeX.';
    }
  });
});
