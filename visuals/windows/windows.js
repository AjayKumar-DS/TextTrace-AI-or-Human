// Places the windows: grid, dragging, resizing, full screen and the ⓘ box. Streamlit draws what is inside.
// HIDDEN (from panels.py) = the views that are closed for this text.
(function () {
  const page = window.parent, doc = page.document;
  const WINDOW = '[class*="st-key-window_"]', BAR = '[class*="st-key-bar_"]';
  const GAP = 12, EDGE = 7, MIN_W = 260, MIN_H = 180;  // px

  // Saved on the page, so it is still there after a Streamlit rerun. Each set of open windows has its own layout, so
  // opening a window again brings the old places back. Places are 0 to 1, so they fit any screen size.
  const state = page.windowState ??= { layouts: {}, boxes: {}, full: null, info: {}, hidden: HIDDEN };
  if (state.hidden !== HIDDEN) Object.assign(state, { full: null, hidden: HIDDEN });

  const canvas = () => doc.querySelector('.st-key-canvas');
  const windows = () => [...doc.querySelectorAll(WINDOW)];
  const nameOf = w => w.className.match(/st-key-window_(\w+)/)[1];
  const clamp = (value, low, high) => Math.max(low, Math.min(value, high));
  const toFront = w => { w.style.zIndex = 1 + Math.max(10, ...windows().map(x => +x.style.zIndex)); };

  // ---- placing the windows
  function place() {
    windows().forEach(w => {
      const name = nameOf(w), box = state.boxes[name];
      for (const side in box) w.style[side] = 100 * box[side] + '%';
      w.dataset.full = state.full === name;
      w.dataset.info = !!state.info[name];
    });
  }

  function placeAndRedraw() {
    place();
    page.dispatchEvent(new Event('resize'));  // makes the charts fit their window
  }

  // the place of one cell in the grid
  function cell(row, col, rows, cols) {
    const { clientWidth: W, clientHeight: H } = canvas();
    const w = (W - GAP * (cols - 1)) / cols, h = (H - GAP * (rows - 1)) / rows;
    return { left: col * (w + GAP) / W, top: row * (h + GAP) / H, width: w / W, height: h / H };
  }

  // up to 2 windows: below each other; more: two rows
  function grid(names) {
    const n = names.length;
    const rows = n < 3 ? Array(n).fill(1) : [Math.ceil(n / 2), Math.floor(n / 2)];
    const cells = rows.flatMap((cols, r) => [...Array(cols).keys()].map(c => cell(r, c, rows.length, cols)));
    return Object.fromEntries(names.map((name, i) => [name, cells[i]]));
  }

  // false when a chart is larger than its window
  const chartsFit = () => [...doc.querySelectorAll('.js-plotly-plot')].every(plot => {
    const svg = plot.querySelector('.main-svg');
    return !svg || svg.clientHeight <= plot.parentElement.clientHeight + 2;
  });

  // Streamlit can redraw at any time, so look often if windows opened, closed or changed size
  let seen = '';
  function check() {
    const c = canvas();
    if (!c) return;
    const open = windows(), names = open.map(nameOf), now = [names, c.clientWidth, c.clientHeight].join();
    if (now === seen) return chartsFit() ? place() : placeAndRedraw();
    seen = now;
    if (!names.includes(state.full)) state.full = null;
    state.boxes = state.layouts[names] ??= grid(names);
    placeAndRedraw();
  }

  // ---- the buttons
  function toggleFull(name) {  // full screen also shows the ⓘ text
    if (state.full) state.info[state.full] = false;
    state.full = state.full === name ? null : name;
    if (state.full) state.info[name] = true;
    placeAndRedraw();
  }

  function toggleInfo(name) {
    state.info[name] = !state.info[name];
    placeAndRedraw();
  }

  function resetLayout() {
    if (state.full) toggleFull(state.full);
    state.layouts = {};
    seen = '';
    check();
  }

  function onClick(e) {
    const w = e.target.closest(WINDOW);
    if (e.target.closest('.st-key-show_all button')) { state.info = {}; resetLayout(); }
    else if (e.target.closest('.st-key-tidy button')) resetLayout();
    else if (e.target.closest('.full-btn')) toggleFull(nameOf(w));
    else if (e.target.closest('.info-btn, .info-close')) toggleInfo(nameOf(w));
  }

  // ---- dragging and resizing
  const onBar = e => e.target.closest(BAR) && !e.target.closest('button, .winfo');

  // which edge is under the mouse: x = -1 left, 1 right; y = -1 top, 1 bottom
  function edgesAt(w, e) {
    if (!w || state.full === nameOf(w)) return null;
    const r = w.getBoundingClientRect();
    const x = e.clientX - r.left < EDGE ? -1 : r.right - e.clientX < EDGE ? 1 : 0;
    const y = e.clientY - r.top < EDGE ? -1 : r.bottom - e.clientY < EDGE ? 1 : 0;
    return x || y ? { x, y } : null;
  }

  function setCursor(cursor) {
    doc.body.style.setProperty('--cursor', cursor);
    doc.body.classList.toggle('window-cursor', !!cursor);
  }

  function showCursor(e) {
    if (e.buttons || !e.target.closest) return;
    const edges = edgesAt(e.target.closest(WINDOW), e);
    setCursor(!edges ? '' : !edges.y ? 'ew-resize' : !edges.x ? 'ns-resize'
      : edges.x === edges.y ? 'nwse-resize' : 'nesw-resize');
  }

  // move one edge by d, but keep the window large enough
  function stretch(start, size, edge, d, min) {
    if (edge > 0) return [start, clamp(size + d, min, 1 - start)];
    if (edge === 0) return [start, size];
    const moved = clamp(start + d, 0, start + size - min);
    return [moved, start + size - moved];
  }

  function onMouseDown(e) {
    const w = e.target.closest(WINDOW);
    if (!w) return;
    toFront(w);
    const name = nameOf(w), edges = edgesAt(w, e);
    if (state.full === name || !(edges || onBar(e))) return;
    e.preventDefault();
    if (edges) e.stopPropagation();  // the chart below must not react
    else setCursor('move');

    const { clientWidth: W, clientHeight: H } = canvas(), old = state.boxes[name];
    let moved = false;
    function move(now) {
      const dx = now.clientX - e.clientX, dy = now.clientY - e.clientY;
      if (!moved && Math.hypot(dx, dy) <= 3) return;  // a click, not a drag
      moved = true;
      if (edges) {
        const [left, width] = stretch(old.left, old.width, edges.x, dx / W, MIN_W / W);
        const [top, height] = stretch(old.top, old.height, edges.y, dy / H, MIN_H / H);
        state.boxes[name] = { left, top, width, height };
      } else {  // keep the title bar on the screen
        const left = clamp(old.left + dx / W, 0, 1 - 80 / W), top = clamp(old.top + dy / H, 0, 1 - 40 / H);
        state.boxes[name] = { ...old, left, top };
      }
      place();
    }
    function stop() {
      doc.removeEventListener('mousemove', move);
      doc.removeEventListener('mouseup', stop);
      setCursor('');
      if (moved) placeAndRedraw();
    }
    doc.addEventListener('mousemove', move);
    doc.addEventListener('mouseup', stop);
  }

  // ---- start. Streamlit runs this script again and again, so stop the old one first
  page.stopWindows?.();
  const listeners = [
    ['mousedown', onMouseDown, true],  // true = before the chart gets it
    ['mousemove', showCursor],
    ['click', onClick],
    ['dblclick', e => { if (onBar(e)) toggleFull(nameOf(e.target.closest(WINDOW))); }],
    ['transitionend', e => { if (e.target.matches?.(WINDOW)) page.dispatchEvent(new Event('resize')); }],
    ['keydown', e => { if (e.key === 'Escape' && state.full) toggleFull(state.full); }],
  ];
  listeners.forEach(([event, run, first]) => doc.addEventListener(event, run, first));
  const timer = setInterval(check, 200);
  page.stopWindows = () => {
    clearInterval(timer);
    listeners.forEach(([event, run, first]) => doc.removeEventListener(event, run, first));
  };
})();
