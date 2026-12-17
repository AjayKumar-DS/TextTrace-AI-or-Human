// Experiment: windows on the canvas. Windows fill the canvas in the order they were opened: two one above the other,
// three side by side, or two rows (3 + 2 for five windows, 3 + 3 for six), each row split evenly. They stay in that grid until the user
// drags or resizes one; "Tidy up" brings the grid back, "Open all" puts every view back in its default place. Drag by
// the title bar, resize from any edge or corner, click to bring to the front, ⤢ (or double-click the title bar) for
// full screen, ⓘ for how the view is made. Everything is kept in sessionStorage, so a Streamlit rerun moves nothing.
(function () {
  const OPEN_NOW = typeof OPEN === 'undefined' ? null : OPEN;  // the open views, from Python, in the order opened
  const RESET_NOW = typeof RESET !== 'undefined' && RESET;  // the verdict changed which views are shown: lay out afresh
  const doc = window.parent.document, store = window.parent.sessionStorage, KEY = 'texttrace-windows';
  const COLS = 3, ROWS = 2, GAP = 6;
  const load = () => Object.assign({ pos: {}, auto: true, max: null, info: [] }, JSON.parse(store.getItem(KEY) || '{}'));
  const save = s => store.setItem(KEY, JSON.stringify(s));
  const nameOf = w => [...w.classList].find(c => c.startsWith('st-key-wnd_')).slice('st-key-wnd_'.length);
  const WND = '.st-key-canvas [class*="st-key-wnd_"]';
  const windows = () => [...doc.querySelectorAll(WND)];  // in the order they were opened
  const canvasEl = () => doc.querySelector('.st-key-canvas');
  doc.__wz = doc.__wz || 10;

  // plotly charts only follow the window size after a resize event
  let timer = null;
  const poke = () => { clearTimeout(timer); timer = setTimeout(() => window.parent.dispatchEvent(new Event('resize')), 120); };
  const ro = new ResizeObserver(poke);

  function setBox(w, p) {
    Object.assign(w.style, { left: p.x + 'px', top: p.y + 'px', width: p.w + 'px', height: p.h + 'px' });
  }

  // a saved place pulled back inside the canvas (it may have been saved when the canvas was bigger)
  function inside(p) {
    const c = canvasEl(), w = Math.min(p.w, c.clientWidth), h = Math.min(p.h, c.clientHeight);
    return { x: Math.min(Math.max(0, p.x), c.clientWidth - w), y: Math.min(Math.max(0, p.y), c.clientHeight - h), w, h };
  }

  function remember(w) {
    if (!w.isConnected || !w.style.left || w.dataset.max === '1') return;
    const s = load();
    s.pos[nameOf(w)] = { x: w.offsetLeft, y: w.offsetTop, w: w.offsetWidth, h: w.offsetHeight };
    save(s);
  }

  // slot i of the grid: 0 1 2 on the first row, 3 4 5 on the second
  function slot(i) {
    const canvas = canvasEl();
    const cw = (canvas.clientWidth - GAP * (COLS + 1)) / COLS, ch = (canvas.clientHeight - GAP * (ROWS + 1)) / ROWS;
    const n = i % (COLS * ROWS), shift = Math.floor(i / (COLS * ROWS)) * 28;
    return { x: GAP + (n % COLS) * (cw + GAP) + shift, y: GAP + Math.floor(n / COLS) * (ch + GAP) + shift, w: cw, h: ch };
  }

  function place(w, p, s) {
    setBox(w, p);
    s.pos[nameOf(w)] = p;
  }

  // every open window in the grid, in the order they were opened: two windows one above the other (the charts are
  // wide), three side by side, more in two rows with the fuller row on top (3 + 2, 3 + 3)
  function tidy() {
    const canvas = canvasEl(), ws = windows();
    if (!canvas || !ws.length) return;
    const n = ws.length, top = Math.min(3, Math.ceil(n / 2));
    const rows = n === 2 ? [1, 1] : n <= 3 ? [n] : [top, n - top];
    const h = (canvas.clientHeight - GAP * (rows.length + 1)) / rows.length, s = load();
    let i = 0;
    rows.forEach((cols, r) => {
      const w = (canvas.clientWidth - GAP * (cols + 1)) / cols;
      for (let c = 0; c < cols; c++, i++) place(ws[i], { x: GAP + c * (w + GAP), y: GAP + r * (h + GAP), w, h }, s);
    });
    save(s);
    poke();
  }

  // after the user moved things: the first slot no window covers by more than a fifth
  function freeSlot(others) {
    const cover = (p, o) => Math.max(0, Math.min(p.x + p.w, o.offsetLeft + o.offsetWidth) - Math.max(p.x, o.offsetLeft)) *
                            Math.max(0, Math.min(p.y + p.h, o.offsetTop + o.offsetHeight) - Math.max(p.y, o.offsetTop));
    for (let i = 0; i < COLS * ROWS; i++) {
      const p = slot(i);
      if (!others.some(o => cover(p, o) > 0.2 * p.w * p.h)) return p;
    }
    return slot(COLS * ROWS + others.length);  // no room: a little down and right of the first slot
  }

  function manual() { const s = load(); if (s.auto) { s.auto = false; save(s); } }

  // Streamlit draws the windows by position, so after one closes the next view reuses its box: check the name each time
  function setup(w, s) {
    const name = nameOf(w);
    if (w.__name !== name) {
      w.__name = name;
      w.style.zIndex = ++doc.__wz;
      w.style.left = '';
      ro.observe(w);
    }
    if (!w.style.left && s.pos[name]) setBox(w, inside(s.pos[name]));
    w.dataset.max = s.max === name ? '1' : '';
    w.dataset.info = s.info.includes(name) ? '1' : '';
  }

  // full screen opens the description beside the plot; leaving full screen closes it again (ⓘ still reopens it)
  function toggleMax(w) {
    const s = load(), name = nameOf(w), was = s.max;
    s.max = was === name ? null : name;
    s.info = s.info.filter(n => n !== was && n !== s.max).concat(s.max ? [s.max] : []);
    save(s);
    windows().forEach(x => {
      x.dataset.max = s.max === nameOf(x) ? '1' : '';
      x.dataset.info = s.info.includes(nameOf(x)) ? '1' : '';
    });
    if (s.max) w.style.zIndex = ++doc.__wz;
    poke();
  }

  function toggleInfo(w, show) {
    const s = load(), name = nameOf(w);
    s.info = s.info.filter(n => n !== name).concat(show ? [name] : []);
    save(s);
    w.dataset.info = show ? '1' : '';
    if (w.dataset.max === '1') poke();  // in full screen the plot gets narrower or wider
  }

  // the canvas reaches down to the bottom of the screen, however tall the toolbar above it wraps
  function fitCanvas() {
    const canvas = canvasEl();
    if (!canvas) return false;
    const main = doc.querySelector('[data-testid="stMain"]');
    if (main && main.scrollTop) main.scrollTop = 0;  // one screen: a click that focuses a button must not scroll it
    const scrolled = 0;
    const top = canvas.getBoundingClientRect().top + scrolled;  // from the top of the page, not of the screen
    const h = Math.max(300, window.parent.innerHeight - top - 12);
    if (canvas.style.height === h + 'px') return false;
    canvas.style.setProperty('height', h + 'px', 'important');
    return true;
  }

  let lastSet = null;
  function tick() {
    if (!canvasEl()) return;
    const resized = fitCanvas(), ws = windows(), names = ws.map(nameOf), set = names.join(','), s = load();
    if (OPEN_NOW) {  // a closed window forgets its place, so it reopens in a free slot
      const gone = Object.keys(s.pos).filter(n => !OPEN_NOW.includes(n));
      gone.forEach(n => { delete s.pos[n]; });
      if (s.max && !OPEN_NOW.includes(s.max)) s.max = null;
      if (!OPEN_NOW.length) s.auto = true;  // an empty canvas starts over in the grid
      if (gone.length || !OPEN_NOW.length) save(s);
    }
    // the canvas changed size (browser window, toolbar wrapping onto a second line): the grid is laid out again, a
    // layout the user made is scaled to the new size, so no window ends up outside the canvas
    const canvas = canvasEl(), cw = canvas.clientWidth, ch = canvas.clientHeight;
    const scaled = s.cw && (s.cw !== cw || s.ch !== ch);
    if (scaled && !s.auto) {
      const fx = cw / s.cw, fy = ch / s.ch;
      Object.values(s.pos).forEach(p => { p.x *= fx; p.w *= fx; p.y *= fy; p.h *= fy; });
      ws.forEach(w => { w.style.left = ''; });  // setup() puts each window at its scaled place
    }
    if (s.cw !== cw || s.ch !== ch) { s.cw = cw; s.ch = ch; save(s); }
    ws.forEach(w => setup(w, s));
    if (s.auto) {
      if (set !== lastSet || resized || scaled) tidy();
    } else {
      const placed = ws.filter(w => s.pos[nameOf(w)]);
      ws.filter(w => !s.pos[nameOf(w)]).forEach(w => { place(w, freeSlot(placed), s); placed.push(w); });
      save(s);
    }
    lastSet = set;
  }

  // everything is listened for on the page, not on each window, because Streamlit swaps the windows' insides
  // which edges of a window the pointer is on (within EDGE px inside its border); full screen has none
  const EDGE = 7, MIN_W = 260, MIN_H = 180;
  const edgesAt = (w, e) => {
    if (!w || w.dataset.max === '1') return null;
    const r = w.getBoundingClientRect();
    const ed = { l: e.clientX - r.left < EDGE, r: r.right - e.clientX < EDGE, t: e.clientY - r.top < EDGE,
                 b: r.bottom - e.clientY < EDGE };
    return ed.l || ed.r || ed.t || ed.b ? ed : null;
  };
  const cursorFor = ed => !ed ? '' : (ed.l || ed.r) && (ed.t || ed.b) ? ((ed.l && ed.t) || (ed.r && ed.b) ? 'nwse' : 'nesw')
                                   : ed.l || ed.r ? 'ew' : 'ns';
  const hover = e => {  // the resize pointer near an edge (not while a button is held)
    if (e.buttons) return;
    const w = e.target.closest && e.target.closest(WND), want = cursorFor(edgesAt(w, e));
    if (doc.body.dataset.wedge !== want) doc.body.dataset.wedge = want;
  };
  function resizeFrom(w, ed, e) {
    e.preventDefault();
    e.stopPropagation();  // a chart under the edge must not start a zoom
    const canvas = canvasEl(), sx = e.clientX, sy = e.clientY;
    const o = { x: w.offsetLeft, y: w.offsetTop, w: w.offsetWidth, h: w.offsetHeight };
    doc.body.classList.add('wresizing');
    const move = ev => {
      const dx = ev.clientX - sx, dy = ev.clientY - sy, p = { ...o };
      if (ed.r) p.w = Math.min(Math.max(MIN_W, o.w + dx), canvas.clientWidth - o.x);
      if (ed.b) p.h = Math.min(Math.max(MIN_H, o.h + dy), canvas.clientHeight - o.y);
      if (ed.l) { p.x = Math.min(Math.max(0, o.x + dx), o.x + o.w - MIN_W); p.w = o.w + o.x - p.x; }
      if (ed.t) { p.y = Math.min(Math.max(0, o.y + dy), o.y + o.h - MIN_H); p.h = o.h + o.y - p.y; }
      setBox(w, p);
    };
    const stop = () => {
      doc.removeEventListener('mousemove', move);
      doc.removeEventListener('mouseup', stop);
      doc.body.classList.remove('wresizing');
      doc.body.dataset.wedge = '';
      if (w.offsetWidth !== o.w || w.offsetHeight !== o.h) { manual(); remember(w); }
    };
    doc.addEventListener('mousemove', move);
    doc.addEventListener('mouseup', stop);
  }

  const down = e => {
    const w = e.target.closest && e.target.closest(WND);
    if (!w) return;
    w.style.zIndex = ++doc.__wz;
    if (w.dataset.max === '1') return;
    const ed = edgesAt(w, e);
    if (ed) { resizeFrom(w, ed, e); return; }
    if (!e.target.closest('[class*="st-key-wbar_"]') || e.target.closest('button, .winfo-box')) return;
    e.preventDefault();
    const canvas = canvasEl(), sx = e.clientX, sy = e.clientY, ox = w.offsetLeft, oy = w.offsetTop;
    let moved = false;
    doc.body.classList.add('wdragging');
    const move = ev => {
      moved = moved || Math.abs(ev.clientX - sx) + Math.abs(ev.clientY - sy) > 3;
      w.style.left = Math.max(0, Math.min(ox + ev.clientX - sx, canvas.clientWidth - 80)) + 'px';
      w.style.top = Math.max(0, Math.min(oy + ev.clientY - sy, canvas.clientHeight - 40)) + 'px';
    };
    const up = () => {
      doc.removeEventListener('mousemove', move);
      doc.removeEventListener('mouseup', up);
      doc.body.classList.remove('wdragging');
      if (moved) { manual(); remember(w); }
    };
    doc.addEventListener('mousemove', move);
    doc.addEventListener('mouseup', up);
  };
  const dbl = e => {
    const w = e.target.closest && e.target.closest(WND);
    if (w && e.target.closest('[class*="st-key-wbar_"]') && !e.target.closest('button, .winfo-box')) toggleMax(w);
  };
  const reset = all => {  // back to the grid; "Open all" also forgets every place and every open description
    const s = load();
    s.info = all ? [] : s.info.filter(n => n !== s.max);
    if (all) s.pos = {};
    s.auto = true;
    s.max = null;
    save(s);
    windows().forEach(x => { x.dataset.max = ''; x.dataset.info = s.info.includes(nameOf(x)) ? '1' : ''; });
    lastSet = null;  // tidy again once Streamlit has drawn the windows in their default order
    tidy();
  };
  const click = e => {
    const t = e.target.closest ? e.target : null, w = t && t.closest(WND);
    if (!t) return;
    if (t.closest('.st-key-win_tidy button')) reset(false);
    else if (t.closest('.st-key-win_open_all button')) reset(true);
    else if (w && t.closest('.wmaxb')) toggleMax(w);
    else if (w && t.closest('.winfob')) toggleInfo(w, w.dataset.info !== '1');
    else if (w && t.closest('.winfo-x')) toggleInfo(w, false);
  };
  const key = e => {
    if (e.key !== 'Escape') return;
    const w = windows().find(x => x.dataset.max === '1');
    if (w) toggleMax(w);
  };

  if (doc.__winOff) doc.__winOff();
  // mousedown in the capture phase, so an edge wins over whatever chart lies under it
  const on = [['mousedown', down, true], ['mousemove', hover, false], ['dblclick', dbl, false],
              ['click', click, false], ['keydown', key, false]];
  on.forEach(([ev, f, cap]) => doc.addEventListener(ev, f, cap));
  windows().forEach(w => { w.__name = null; });  // a fresh script sets every window up again
  // a fresh page (opened or reloaded) and a verdict that changes the shown views both start from the tidy grid
  const freshPage = !window.parent.__texttraceWindows;
  window.parent.__texttraceWindows = true;
  if (RESET_NOW || freshPage) {
    const s = load();
    s.pos = {};
    s.auto = true;
    s.max = null;
    save(s);
  }
  const every = setInterval(tick, 300);
  doc.__winOff = () => {
    on.forEach(([ev, f, cap]) => doc.removeEventListener(ev, f, cap));
    doc.body.dataset.wedge = '';
    clearInterval(every);
    ro.disconnect();
  };
})();
