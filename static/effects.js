/* React Bits 효과 두 가지를 순수 JS로 옮긴 것 (React Bits: MIT + Commons Clause)
 *  - TargetCursor: 카드·차트·표 행에 마우스를 올리면 모서리 네 개가 대상을 감싼다
 *  - CountUp: data-countup 이 붙은 숫자가 이전 값(처음엔 0)에서 새 값까지 올라간다
 * Streamlit은 위젯을 누를 때마다 화면을 다시 그리므로, 한 번만 설치하고 바뀐 요소만 다시 찾는다. */
(() => {
  if (window.__wfEffects) return;
  window.__wfEffects = true;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const MAIN = '[data-testid="stMain"]';

  /* ---------- CountUp ---------- */
  const lastValue = new Map();  // data-countup-key → 마지막으로 보여 준 값
  const fmt = (v, el) => {
    const d = +el.dataset.decimals || 0;
    const n = new Intl.NumberFormat('en-US', {minimumFractionDigits: d, maximumFractionDigits: d, useGrouping: el.dataset.group !== '0'}).format(v);
    return n;
  };
  const run = el => {
    el.dataset.cuDone = '1';
    const to = +el.dataset.countup, key = el.dataset.countupKey, from = key && lastValue.has(key) ? lastValue.get(key) : 0;
    if (key) lastValue.set(key, to);
    if (reduce || from === to) { el.textContent = fmt(to, el); return; }
    const dur = 1600, t0 = performance.now();
    el.style.fontVariantNumeric = 'tabular-nums';
    const step = now => {
      const t = Math.min(1, (now - t0) / dur), e = t === 1 ? 1 : 1 - Math.pow(2, -10 * t);  // easeOutExpo: 스프링처럼 빠르게 다가가 멈춘다
      el.textContent = fmt(from + (to - from) * e, el);
      if (t < 1 && el.isConnected) requestAnimationFrame(step);
    };
    el.textContent = fmt(from, el);
    requestAnimationFrame(step);
  };
  const seen = new IntersectionObserver(entries => entries.forEach(en => {
    if (en.isIntersecting) { seen.unobserve(en.target); run(en.target); }
  }), {threshold: 0.3});
  let scanQueued = false;
  const scan = () => {
    scanQueued = false;
    document.querySelectorAll('[data-countup]:not([data-cu-done]):not([data-cu-watch])').forEach(el => {
      el.dataset.cuWatch = '1'; seen.observe(el);
    });
  };
  new MutationObserver(() => { if (!scanQueued) { scanQueued = true; requestAnimationFrame(scan); } })
    .observe(document.body, {childList: true, subtree: true});
  scan();

  /* ---------- TargetCursor ---------- */
  const fine = matchMedia('(hover: hover) and (pointer: fine)');
  const OPT = {
    targetSelector: '.wf .card, .wf .mcard, [data-testid="stVegaLiteChart"], .wf tbody tr, .wf details > summary, [class*="st-key-card-"]',
    cursorColor: '#ffffff', blendMode: 'difference', spinDuration: 2, hoverDuration: 0.2, parallaxOn: true,
    size: 36, cornerSize: 12, thickness: 3, padding: 6, matchRadius: true, dotSize: 4, showLabel: true, clickEffect: true
  };
  const CORNER_ANGLES = [0, 90, 180, 270], QUARTER = Math.PI / 2;
  const spring = (st, goal, k, c, dt) => { const h = dt / 2; for (let i = 0; i < 2; i++) { st.v += (k * (goal - st.x) - c * st.v) * h; st.x += st.v * h; } };
  const labelOf = el => {
    if (el.matches('.card, .mcard')) return (el.querySelector('.k') || {}).textContent || '';
    if (el.matches('[data-testid="stVegaLiteChart"]')) return '값 보기';
    if (el.matches('tr')) return el.cells && el.cells[0] ? el.cells[0].textContent : '';
    if (el.matches('summary')) return el.parentElement && el.parentElement.open ? '닫기' : '열기';
    const eb = el.querySelector('.eyebrow'); return eb ? eb.textContent : '';
  };

  const root = document.createElement('div');
  root.className = 'target-cursor'; root.setAttribute('aria-hidden', 'true');
  root.style.mixBlendMode = OPT.blendMode; root.style.opacity = '0';
  const corners = CORNER_ANGLES.map(() => { const s = document.createElement('span'); s.className = 'target-cursor__corner'; root.appendChild(s); return s; });
  const dot = document.createElement('span'); dot.className = 'target-cursor__dot'; root.appendChild(dot);
  const label = document.createElement('span'); label.className = 'target-cursor__label'; root.appendChild(label);
  document.body.appendChild(root);

  const pointer = {x: 0, y: 0, inside: false, seen: false, pressed: false};
  const cX = {x: 0, v: 0}, cY = {x: 0, v: 0}, hW = {x: 0, v: 0}, hH = {x: 0, v: 0}, rad = {x: 0, v: 0};
  const turn = {x: 0, v: 0}, lock = {x: 0, v: 0}, press = {x: 0, v: 0}, presence = {x: 0, v: 0};
  let target = null, targetRadius = 0, quarter = 0, spinSpeed = 0, raf = 0, last = 0, lastLabel = '';

  const setHidden = () => document.documentElement.classList.toggle('tc-on', pointer.inside);
  const inMain = node => !!(node && node.closest && node.closest(MAIN));
  // 입력 위젯 위에서는 평소 커서를 돌려준다
  const onWidget = node => !!(node && node.closest && node.closest('[data-testid="stSidebar"], input, textarea, select, button, [role="slider"], [data-baseweb="select"], [data-baseweb="popover"]'));
  const findTarget = node => (node && node.closest ? node.closest(OPT.targetSelector) : null);
  const lockOn = next => {
    if (next === target) return;
    target = next;
    if (target) { quarter = Math.round(turn.x / QUARTER); targetRadius = parseFloat(getComputedStyle(target).borderTopLeftRadius) || 0; spinSpeed = 0; }
  };

  const frame = now => {
    raf = 0;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60; last = now;
    if (target && !target.isConnected) lockOn(null);
    const rect = target ? target.getBoundingClientRect() : null;
    const locked = !!rect && pointer.inside;
    const snapW = 4.6 / Math.max(0.05, OPT.hoverDuration), snapK = snapW * snapW, snapC = 2 * 0.62 * snapW;
    spring(presence, pointer.inside ? 1 : 0, 260, 32, dt);
    spring(lock, locked ? 1 : 0, snapK, 2 * snapW, dt);
    spring(press, pointer.pressed && OPT.clickEffect ? 1 : 0, 900, 40, dt);

    const px = pointer.x, py = pointer.y;
    let gx = px, gy = py, gw = OPT.size / 2, gh = OPT.size / 2, gr = Math.min(2, OPT.cornerSize / 4);
    if (locked) {
      const cx = rect.left + rect.width / 2, cy = rect.top + rect.height / 2, lean = OPT.parallaxOn ? 0.08 : 0;
      gx = cx + (px - cx) * lean; gy = cy + (py - cy) * lean;
      const odd = Math.abs(quarter) % 2 === 1, w = rect.width / 2 + OPT.padding, h = rect.height / 2 + OPT.padding;
      gw = odd ? h : w; gh = odd ? w : h;
      gr = OPT.matchRadius ? Math.min(targetRadius + Math.max(0, OPT.padding), OPT.cornerSize) : 0;
    }
    if (!pointer.inside && presence.x < 0.01) pointer.seen = false;
    if (!pointer.seen) { cX.x = gx; cY.x = gy; hW.x = gw; hH.x = gh; pointer.seen = pointer.inside; }
    const follow = locked ? snapK : 2200, followC = locked ? snapC : 2 * Math.sqrt(2200);
    spring(cX, gx, follow, followC, dt); spring(cY, gy, follow, followC, dt);
    spring(hW, gw, snapK, snapC, dt); spring(hH, gh, snapK, snapC, dt); spring(rad, gr, snapK, 2 * snapW, dt);
    if (locked) spring(turn, quarter * QUARTER, snapK, snapC, dt);
    else { const sp = OPT.spinDuration > 0 && !reduce ? Math.PI * 2 / OPT.spinDuration : 0; spinSpeed += (sp - spinSpeed) * (1 - Math.exp(-dt * 3)); turn.v = spinSpeed; turn.x += spinSpeed * dt; }

    const squeeze = 1 - press.x * 0.14, cos = Math.cos(turn.x), sin = Math.sin(turn.x);
    const w = Math.max(0, hW.x) * squeeze, h = Math.max(0, hH.x) * squeeze;
    const local = [[-w, -h], [w, -h], [w, h], [-w, h]], r = Math.max(0, Math.min(rad.x, OPT.cornerSize)), deg = turn.x * 180 / Math.PI;
    let left = Infinity, top = Infinity;
    corners.forEach((c, i) => {
      const [lx, ly] = local[i], x = cX.x + lx * cos - ly * sin, y = cY.x + lx * sin + ly * cos;
      left = Math.min(left, x); top = Math.min(top, y);
      c.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0) rotate(${(CORNER_ANGLES[i] + deg).toFixed(2)}deg)`;
      c.style.width = c.style.height = OPT.cornerSize + 'px';
      c.style.borderWidth = `${OPT.thickness}px 0 0 ${OPT.thickness}px`;
      c.style.borderTopLeftRadius = r.toFixed(2) + 'px';
    });
    dot.style.transform = `translate3d(${px}px, ${py}px, 0) translate(-50%, -50%) scale(${(1 - press.x * 0.35).toFixed(3)})`;
    dot.style.width = dot.style.height = OPT.dotSize + 'px';
    const text = OPT.showLabel && target ? labelOf(target) : '';
    if (text && text !== lastLabel) { label.textContent = text; lastLabel = text; }
    const shown = text ? Math.max(0, Math.min(1, lock.x)) : 0;
    label.style.transform = `translate3d(${left.toFixed(2)}px, ${(top - 8).toFixed(2)}px, 0) translateY(-100%) translateY(${((1 - shown) * 4).toFixed(2)}px)`;
    label.style.opacity = shown.toFixed(3);
    root.style.opacity = Math.max(0, Math.min(1, presence.x)).toFixed(3);

    const resting = !pointer.inside && presence.x < 0.002 && Math.abs(presence.v) < 0.002 && Math.abs(lock.x) < 0.002 && Math.abs(press.x) < 0.002;
    const spinning = pointer.inside && !locked && spinSpeed > 0.0001;
    const moving = Math.abs(cX.v) + Math.abs(cY.v) + Math.abs(hW.v) + Math.abs(hH.v) + Math.abs(turn.v) > 0.01 ||
      Math.abs(gx - cX.x) + Math.abs(gy - cY.x) > 0.05 || Math.abs(lock.v) + Math.abs(press.v) + Math.abs(presence.v) > 0.001;
    if (!resting && (spinning || moving || locked)) raf = requestAnimationFrame(frame); else last = 0;
  };
  const wake = () => { if (!raf) raf = requestAnimationFrame(frame); };

  const update = node => {
    const inside = fine.matches && inMain(node) && !onWidget(node);
    if (inside !== pointer.inside) { pointer.inside = inside; setHidden(); }
    lockOn(inside ? findTarget(node) : null); wake();
  };
  addEventListener('pointermove', e => {
    if (e.pointerType && e.pointerType !== 'mouse') return;
    pointer.x = e.clientX; pointer.y = e.clientY; update(e.target);
  }, {passive: true});
  addEventListener('pointerdown', e => { if (!e.pointerType || e.pointerType === 'mouse') { pointer.pressed = true; wake(); } }, {passive: true});
  addEventListener('pointerup', () => { pointer.pressed = false; wake(); }, {passive: true});
  addEventListener('scroll', () => { if (pointer.inside) update(document.elementFromPoint(pointer.x, pointer.y)); }, {passive: true, capture: true});
  const leave = () => { pointer.inside = false; pointer.pressed = false; lockOn(null); setHidden(); wake(); };
  document.documentElement.addEventListener('pointerleave', leave);
  addEventListener('blur', leave);
})();
