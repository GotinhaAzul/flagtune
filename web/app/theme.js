// Runs before the first paint, on the app and on Work: the chosen theme and
// text size, or whatever the system uses.
(() => {
  const read = () => { try { return JSON.parse(localStorage.getItem('flagtune.look')) || {}; } catch { return {}; } };
  const apply = () => {
    const { theme, size } = read(), root = document.documentElement;
    if (theme === 'light' || theme === 'dark') root.dataset.theme = theme; else delete root.dataset.theme;
    if (size === 'large' || size === 'larger') root.dataset.size = size; else delete root.dataset.size;
    const dark = theme ? theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    let meta = document.querySelector('meta[name=theme-color]');
    if (!meta) { meta = document.createElement('meta'); meta.name = 'theme-color'; document.head.append(meta); }
    meta.content = dark ? '#0f0d19' : '#f5f2ea';
  };
  apply();
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', apply);
  addEventListener('storage', e => { if (e.key === 'flagtune.look') apply(); });
  window.flagtuneLook = {
    get: read,
    set(change) { try { localStorage.setItem('flagtune.look', JSON.stringify({ ...read(), ...change })); } catch {} apply(); },
  };
})();
