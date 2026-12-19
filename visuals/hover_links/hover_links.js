// Linked views: point at something in one view and the same words light up in all the others.
// Drag, or click, to keep them lit. Esc or a click on an empty spot clears.
//
// Views are connected by a "link". A link is the number of a word in the text, or a string:
//   "word:ensuring"                                  every place where this word is used
//   "verdict:AI", "task:generate", "model:claude"    the words where this answer was first
// Charts keep their links in customdata. Each word of the text has its answers in data-ahead and data-peak.
(function () {
  const page = window.parent, doc = page.document;
  const WORD = '.heat-text span:not(.unread)', CLOUD = '.tsvg, .tbars';
  // all charts about the text; the dataset explorer is not about one text
  const PLOT = '.st-key-canvas [class*="st-key-view_"]:not(.st-key-view_explore) .js-plotly-plot';
  const AREA = '.st-key-view_verdict, .st-key-view_models', HEXAGON = '.st-key-view_hexagon';

  const textWords = () => [...doc.querySelectorAll(WORD)];
  const clean = s => s.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '');
  const range = (a, b) => Array.from({ length: Math.abs(b - a) + 1 }, (_, i) => Math.min(a, b) + i);

  // ---- find what belongs to a link: its words, its answers, and if it is a wide part of the text
  const wordsWhere = test => textWords().flatMap((w, i) => test(w) ? [i + 1] : []);  // counted from 1
  const oneWord = n => ({ words: [n], answers: (textWords()[n - 1]?.dataset.ahead ?? '').split(' ') });
  const manyWords = words => words.length === 1 ? oneWord(words[0]) : { words, answers: [], wide: true };

  function target(link) {
    if (typeof link === 'number') return oneWord(link);
    if (link.startsWith('word:')) {
      const words = wordsWhere(w => clean(w.textContent) === link.slice(5));
      return words.length === 1 ? oneWord(words[0]) : { words, answers: [] };
    }
    const ahead = wordsWhere(w => w.dataset.ahead.split(' ').includes(link));
    const words = ahead.length ? ahead : wordsWhere(w => w.dataset.peak.split(' ').includes(link));
    return { words, answers: [link], wide: words.length > 1 };
  }

  // the same as a sentence, for screen readers
  function inWords({ words, answers }) {
    const names = [...new Set(answers.map(a => a.split(':')[1]))].join(', ');
    if (words.length !== 1) return `${names} ${words.length} words`.trim();
    const w = textWords()[words[0] - 1];
    return `Word ${words[0]}: ${w.textContent}. ${w.title}. Ahead: ${names}`;
  }

  // ---- show it in every view; source = where the mouse is
  let kept = null, keptFrom = null;  // the selection, and where it was made

  function show(shown, source) {
    const { words, answers, wide } = shown;
    const on = new Set(words), spans = textWords(), inText = source?.closest('.heat-text');
    spans.forEach((w, i) => {
      w.classList.toggle('marked', on.has(i + 1) && !wide);
      // one word: fade what comes after it; more words: fade all others
      w.classList.toggle('faded', (wide || !inText) && words.length > 0
        && (words.length === 1 ? i >= words[0] : !on.has(i + 1)));
    });
    const first = spans[words[0] - 1];
    if (first && !inText) first.parentElement.scrollTop = first.offsetTop - first.parentElement.clientHeight / 2;

    const used = new Set(words.map(n => clean(spans[n - 1]?.textContent ?? '')));
    doc.querySelectorAll(CLOUD).forEach(box => {
      const lit = [...box.querySelectorAll('.w')].filter(w => w.classList.toggle('on', used.has(w.dataset.word)));
      box.classList.toggle('pointed', lit.length > 0);
    });
    doc.querySelectorAll(PLOT).forEach(plot => {
      const named = words.length === 1 && (kept || !plot.contains(source));  // a hovered chart already shows its own box
      drawOn(plot, shown, named ? spans[words[0] - 1]?.textContent : '');
    });
  }

  function wipe() {
    doc.querySelectorAll('.marked, .faded, .on, .pointed, .current').forEach(e =>
      e.classList.remove('marked', 'faded', 'on', 'pointed', 'current'));
    doc.querySelectorAll('.pointers').forEach(e => e.remove());
  }

  // keep a selection and show the "... selected ×" button; null clears it
  function keep(shown, source) {
    kept = shown?.words.length || shown?.answers.length ? shown : null;
    keptFrom = source;
    kept ? show(kept, source) : wipe();
    const button = doc.querySelector('.picked');
    if (!button) return;
    button.hidden = !kept;
    if (kept) button.textContent = `${kept.words.length} word${kept.words.length === 1 ? '' : 's'} selected ×`;
    say(kept ? 'Selected. ' + inWords(kept) : 'Selection cleared');
  }

  const say = text => { const e = doc.querySelector('.spoken'); if (e) e.textContent = text; };

  // ---- draw marks in a layer above the chart; this is faster than redrawing the chart
  const pixel = (axis, value) => axis._offset + axis.l2p(value);

  // all points with a link, and where they are on the screen
  function points(plot) {
    const layout = plot._fullLayout;
    return plot._fullData.filter(t => t.customdata && typeof t.customdata[0] !== 'undefined').flatMap(t => {
      const x = layout[t.xaxis.replace('x', 'xaxis')], y = layout[t.yaxis.replace('y', 'yaxis')];
      return Array.from(t.customdata, (link, i) => ({ link, x, y, at: t.x[i], px: pixel(x, t.x[i]), py: pixel(y, t.y[i]) }));
    });
  }

  function drawOn(plot, { words, answers, wide }, label) {
    plot.querySelector('.pointers')?.remove();
    const hoverBoxes = plot.querySelector('.hoverlayer')?.closest('svg');
    if (!hoverBoxes) return;
    const layer = Object.assign(doc.createElement('div'), { className: 'pointers' });
    hoverBoxes.before(layer);
    const add = (kind, left, top, width, height) => {
      const mark = layer.appendChild(Object.assign(doc.createElement('div'), { className: kind }));
      Object.assign(mark.style, { left: left + 'px', top: top + 'px', width: width + 'px', height: height + 'px' });
    };
    const addLabel = (x, y) => {  // only one label per chart
      if (!label || layer.querySelector('b')) return;
      const tag = layer.appendChild(Object.assign(doc.createElement('b'), { textContent: label }));
      const side = x > layer.clientWidth / 2 ? { right: layer.clientWidth - x + 14 + 'px' } : { left: x + 14 + 'px' };
      Object.assign(tag.style, side, { top: Math.max(y, 2) + 'px' });
    };

    if (plot.closest(AREA)) {  // area charts: a line per word, or cover everything outside the selection
      const { xaxis: x, yaxis: y } = plot._fullLayout, top = pixel(y, 100), height = pixel(y, 0) - top;
      if (!wide) words.forEach(n => add('line', pixel(x, n) - 1, top, 2, height));
      else [0, ...words].forEach((n, k) => {
        const from = Math.max(n, 1), to = words[k] ?? x.range[1];
        if (to - n > 1 || !words[k]) add('veil', pixel(x, from), top, pixel(x, to) - pixel(x, from), height);
      });
      if (words.length === 1) addLabel(pixel(x, words[0]), top + 8);
      return;
    }
    const on = new Set(words), ahead = new Set(answers), size = words.length === 1 ? 20 : wide ? 5 : 12;
    for (const { link, x, y, at, px, py } of points(plot)) {
      if (on.has(link)) {
        add(wide ? 'dot' : 'ring', px - size / 2, py - size / 2, size, size);
        addLabel(px, py - 10);
      } else if (ahead.delete(link)) {  // an answer: a ring at its corner, or a frame around its column
        if (plot.closest(HEXAGON)) add('ring', px - 20, py - 20, 40, 40);
        else add('column', pixel(x, at - 0.5), y._offset, pixel(x, at + 0.5) - pixel(x, at - 0.5), y._length);
      }
    }
  }

  // ---- the mouse: pointing only shows something while nothing is selected
  let hovered = null, brush = null;  // the link under the mouse, and the current drag

  function point(link, source) {
    hovered = link;
    if (brush || kept) return;
    link ? show(target(link), source) : wipe();
  }
  // saved on the page, so old charts also call the newest version of this script
  page.linkedHover = (plot, p) => point(p && (plot.closest(AREA) ? Math.round(p.x) : p.customdata), plot);

  const linkOf = w => w.dataset.word ? 'word:' + w.dataset.word : textWords().indexOf(w) + 1;
  const wordUnder = e => e.target.closest?.(`${WORD}, .tsvg .w, .tbars .w`);

  function onMouseDown(e) {
    const box = e.target.closest?.(`.heat-text, ${PLOT}, ${CLOUD}`);
    if (e.button || !box || e.target.closest('.updatemenu-container')) return;
    brush = { box, link: hovered, x: e.clientX, y: e.clientY, words: null };
  }

  // the words inside the drag: in the text, along the x axis, or the dots in a rectangle
  function brushed({ box, link, x, y }, e) {
    if (box.matches('.heat-text')) {
      const w = e.target.closest?.(WORD);
      return w && link ? range(link, linkOf(w)) : null;
    }
    if (!box.matches(PLOT)) return null;
    const r = box.getBoundingClientRect();
    if (box.closest(AREA)) {
      const axis = box._fullLayout.xaxis;
      const wordAt = px => Math.max(1, Math.min(Math.round(axis.p2l(px - r.left - axis._offset)), textWords().length));
      return range(wordAt(x), wordAt(e.clientX));
    }
    const inside = (p, a, b) => p >= Math.min(a, b) && p <= Math.max(a, b);
    const found = points(box).filter(p => typeof p.link === 'number'
      && inside(p.px + r.left, x, e.clientX) && inside(p.py + r.top, y, e.clientY)).map(p => p.link);
    return [...new Set(found)].sort((a, b) => a - b);
  }

  function onMouseMove(e) {
    if (!brush || Math.hypot(e.clientX - brush.x, e.clientY - brush.y) < 5) return;
    const words = brushed(brush, e);
    if (!words) return;
    brush.words = words;
    if (words.length) show(manyWords(words), brush.box); else wipe();
    if (!brush.box.matches(PLOT) || brush.box.closest(AREA)) return;
    let frame = doc.querySelector('.brush');  // the rectangle you see while dragging
    frame ??= doc.body.appendChild(Object.assign(doc.createElement('div'), { className: 'brush' }));
    Object.assign(frame.style, { left: Math.min(e.clientX, brush.x) + 'px', top: Math.min(e.clientY, brush.y) + 'px',
      width: Math.abs(e.clientX - brush.x) + 'px', height: Math.abs(e.clientY - brush.y) + 'px' });
  }

  function onMouseUp() {
    if (!brush) return;
    const { words, link, box } = brush;
    brush = null;
    doc.querySelector('.brush')?.remove();
    if (words) keep(words.length ? manyWords(words) : null, box);  // a drag
    else if (link) keep(target(link), box);  // a click on a point or word
    else keep(null);  // a click on an empty spot
  }

  // ---- the keyboard: Tab = next view, arrows = move, Shift + arrows = select more, Enter = keep, Esc = clear
  const linksIn = box => box.matches('.heat-text') || box.closest(AREA) ? range(1, textWords().length)
    : box.matches(PLOT) ? [...new Set(points(box).map(p => p.link))]
    : [...box.querySelectorAll('.w')].map(linkOf);
  const STEP = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1, PageDown: 10, PageUp: -10, Home: -1e9, End: 1e9 };

  function onKey(e) {
    if (e.key === 'Escape' && kept) { e.stopPropagation(); return keep(null); }  // the next Esc closes full screen
    const box = e.target;
    if (!box.matches?.(`.heat-text, ${PLOT}, ${CLOUD}`) || !textWords().length) return;
    const links = linksIn(box);
    if (STEP[e.key]) {
      const at = Math.max(0, Math.min((box.at ?? (STEP[e.key] > 0 ? -1 : links.length)) + STEP[e.key], links.length - 1));
      box.from = e.shiftKey ? box.from ?? box.at ?? at : null;
      box.at = at;
      if (kept) keep(null);
      const [a, b] = [links[box.from ?? at], links[at]];
      box.shown = typeof a === 'number' && typeof b === 'number' ? manyWords(range(a, b)) : target(b);
      wipe();
      show(box.shown);
      box.querySelectorAll('.w').forEach((w, i) => w.classList.toggle('current', i === at));  // shows its card
      say(inWords(box.shown));
    } else if (['Enter', ' '].includes(e.key) && box.shown) keep(box.shown);
    else return;
    e.preventDefault();
  }

  // ---- start. Streamlit runs this script again and again, so stop the old one first
  page.stopLinks?.();
  const listeners = [
    ['mouseover', e => { const w = wordUnder(e); if (w) point(linkOf(w), w); }],
    ['mouseout', e => { if (wordUnder(e)) point(null); }],
    ['mousedown', onMouseDown], ['mousemove', onMouseMove], ['mouseup', onMouseUp],
    ['keydown', onKey, true],  // true = before windows.js gets the key
    ['focusout', e => { if (e.target.shown && !kept) wipe(); }],
    ['click', e => { if (e.target.closest?.('.picked')) keep(null); }],
  ];
  listeners.forEach(([event, run, first]) => doc.addEventListener(event, run, first));

  // Streamlit can redraw at any time, so look often for new charts and windows with a new size
  let text = '', sizes = '';
  function check() {
    doc.querySelectorAll(PLOT).forEach(plot => {
      if (plot.linked || !plot.on) return;
      plot.linked = true;
      plot.on('plotly_hover', e => page.linkedHover(plot, e.points[0]));
      plot.on('plotly_unhover', () => page.linkedHover(plot, null));
    });
    const boxes = [...doc.querySelectorAll(`.heat-text, ${PLOT}, ${CLOUD}`)];
    boxes.filter(box => box.tabIndex < 0).forEach(box => {
      const title = box.closest('[class*="st-key-window_"]')?.querySelector('.wbar span').textContent ?? 'Your text';
      box.tabIndex = 0;
      box.setAttribute('role', 'group');
      box.setAttribute('aria-label', `${title}. Arrow keys move, Shift and arrows select, Enter keeps, Escape clears.`);
    });
    const newText = doc.querySelector('.heat-text')?.textContent ?? '';
    const newSizes = boxes.map(box => [box.clientWidth, box.clientHeight]).join();
    if (newText !== text && kept) keep(null);
    else if (newSizes !== sizes && kept) keep(kept, keptFrom);
    [text, sizes] = [newText, newSizes];
  }
  const timer = setInterval(check, 400);
  page.stopLinks = () => {
    clearInterval(timer);
    listeners.forEach(([event, run, first]) => doc.removeEventListener(event, run, first));
  };
})();
