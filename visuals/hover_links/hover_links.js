(function () {
  const doc = window.parent.document;
  function words() { return [...doc.querySelectorAll('.heat-text span:not(.unread)')]; }
  function show(n) {
    const box = doc.querySelector('.heat-text'), ws = words();
    if (!box) return;
    box.classList.add('reading');
    ws.forEach((w, i) => { w.classList.toggle('ahead', i >= n); w.classList.toggle('here', i === n - 1); });
    const cur = ws[n - 1];
    if (cur) box.scrollTop = cur.offsetTop - box.offsetTop - box.clientHeight / 2;
  }
  function clear() {
    const box = doc.querySelector('.heat-text');
    if (box) box.classList.remove('reading');
    words().forEach(w => w.classList.remove('ahead', 'here', 'match'));
  }
  // word cloud / tug-of-war bars -> text: hovering a word outlines every place it is used and fades the rest
  const norm = s => s.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '');
  function showWord(key) {
    const box = doc.querySelector('.heat-text');
    if (!box) return;
    box.classList.add('reading');
    let first = null;
    words().forEach(w => { const m = norm(w.textContent) === key; w.classList.toggle('ahead', !m);
      w.classList.toggle('match', m); if (m && !first) first = w; });
    if (first) box.scrollTop = first.offsetTop - box.offsetTop - box.clientHeight / 2;
  }
  if (doc.__cloudOff) doc.__cloudOff();
  const WORD = '.tsvg .w, .tbars .w';
  const over = e => { const g = e.target.closest && e.target.closest(WORD); if (g) showWord(g.dataset.word); };
  const out = e => { if (e.target.closest && e.target.closest(WORD)) clear(); };
  doc.addEventListener('mouseover', over);
  doc.addEventListener('mouseout', out);
  doc.__cloudOff = () => { doc.removeEventListener('mouseover', over); doc.removeEventListener('mouseout', out); };
  // verdict chart / ruler dot / Question 3 charts -> text: hovering a point marks that word
  function bind(sel, wordOf) {
    doc.querySelectorAll(sel).forEach(plot => {
      if (plot.__linked || !plot.on) return;
      plot.__linked = true;
      plot.on('plotly_hover', e => { const n = e.points.length && wordOf(e.points[0]); if (n) show(n); });
      plot.on('plotly_unhover', clear);
    });
  }
  setInterval(function () {
    bind('.st-key-verdict .js-plotly-plot', p => Math.round(p.x));
    bind('.st-key-space .js-plotly-plot', p => (typeof p.customdata === 'number' ? p.customdata : null));
    // hexagon dots carry their word number in customdata; the stream's x axis is the word number
    bind('[class*="st-key-q3"] .js-plotly-plot', p => (typeof p.customdata === 'number' ? p.customdata : Math.round(p.x)));
  }, 500);
})();
