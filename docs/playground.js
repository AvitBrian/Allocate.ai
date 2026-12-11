(function () {
  const $ = (id) => document.getElementById(id);
  const NAMES = { neediest: 'Neediest-first', even: 'Even-split sweep', ppo: 'PPO agent', random: 'Random', you: 'You' };
  const HINTS = {
    neediest: 'Hand-written. Takes the move that lowers the imbalance most.',
    even: 'Hand-written. Sweeps the grid row by row, sharing as it goes.',
    ppo: 'Trained with reinforcement learning on 25-school grids.',
    random: 'A random move every step.',
    you: 'Move with the arrow keys or W A S D; Space shares where you stand.',
  };
  const KEYS = { ArrowUp: 0, w: 0, ArrowDown: 1, s: 1, ArrowLeft: 2, a: 2, ArrowRight: 3, d: 3, ' ': 4 };
  const ui = { panel: document.querySelector('.panel'), board: $('board'), size: $('size'), total: $('total'), start: $('start'), play: $('play-btn'),
    speed: $('speed'), status: $('status'), trace: $('trace'), live: $('live'), outcome: $('outcome'),
    manual: document.querySelector('.manual'), startHint: $('start-hint') };
  let sim = window.Allocate, tests = [], ppoSpec = null, ppo = null, cells = [];
  let start = null, before = null, env = null, policy = null, history = [], shared = [], timer = null;

  const chosen = () => document.querySelector('input[name="policy"]:checked').value;
  const custom = () => ui.start.value === 'custom';
  const editing = () => custom() && env && env.steps === 0 && !timer;
  const sum = (grid) => grid.reduce((s, v) => s + v, 0);
  const fmt = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1));
  const clamp = (v, lo, hi, fallback) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.round(v))) : fallback);

  function makePolicy(name) {
    if (name === 'neediest') return new sim.NeediestFirst();
    if (name === 'even') return new sim.EvenSplit();
    if (name === 'ppo') return ppo;
    if (name === 'random') return new sim.RandomPolicy(sim.rng(Date.now()));
    return null;
  }

  function stats(grid) {
    const fair = sum(grid) / grid.length, lo = Math.floor(fair), hi = Math.ceil(fair);
    return { atFair: grid.filter((v) => v >= lo && v <= hi).length, below: grid.filter((v) => v < lo).length,
      empty: grid.filter((v) => v === 0).length, richest: Math.max(...grid), lowest: Math.min(...grid),
      wrong: sim.imbalance(grid), gini: sim.gini(grid), fair };
  }

  // The engine for an n x n grid sharing `total` units; the PPO agent only plays 25 schools.
  function useEngine(n, total) {
    sim = window.Allocate.create(n, total);
    ppo = n === 5 && ppoSpec ? new sim.PPOPolicy(ppoSpec) : null;
    ui.total.value = total;
    $('size-unit').textContent = `${n * n} schools`;
    $('total-hint').textContent = `Fair share: ${fmt(total / (n * n))} per school`;
    const ppoInput = $('p-ppo');
    ppoInput.disabled = !ppo;
    if (ppoInput.disabled && ppoInput.checked) $('p-neediest').checked = true;
    showHint();
  }

  function applySettings() {
    const n = clamp(+ui.size.value, 3, 10, sim.N), total = clamp(+ui.total.value, 1, 5000, sim.TOTAL);
    ui.size.value = n;
    useEngine(n, total);
    ui.board.style.setProperty('--n', n);
    ui.board.replaceChildren();
    cells = Array.from({ length: n * n }, (_, i) => {
      const cell = ui.board.appendChild(document.createElement('div'));
      cell.addEventListener('dblclick', () => moveAgent(i));
      return cell;
    });
    ui.start.replaceChildren();
    if (n === 5 && total === 50) tests.forEach((g, i) => ui.start.add(new Option(`Test grid #${i}`, i)));
    ui.start.add(new Option('Your own grid', 'custom'));
    if (tests.length && n === 5 && total === 50) setStart(tests[0]); else randomGrid();
    onPolicy();
  }

  function setStart(s) { start = { grid: s.grid.slice(), agent: s.agent.slice() }; reset(); }

  function randomGrid() {
    const seed = Math.floor(Math.random() * 1e6);
    ui.start.querySelector('[value="random"]')?.remove();
    ui.start.prepend(new Option(`Random grid ${seed}`, 'random', true, true));
    ui.total.disabled = false;
    setStart(sim.randomStart(sim.rng(seed)));
  }

  // Your own grid: the board becomes inputs, and the total follows what you type.
  function editCell(i, value) {
    start.grid[i] = clamp(value, 0, 999, 0);
    env = new sim.Env(start);
    $('total-hint').textContent = `Fair share: ${fmt(sum(start.grid) / start.grid.length)} per school`;
    ui.total.value = sum(start.grid);
    before = stats(start.grid);
    render();
  }

  function moveAgent(i) {
    if (!editing()) return;
    start.agent = [Math.floor(i / sim.N), i % sim.N];
    reset();
  }

  function commitCustom() {
    if (!editing()) return true;
    const total = sum(start.grid);
    if (total < 1) { ui.status.textContent = 'Give at least one school a unit first.'; return false; }
    const keep = start;
    useEngine(sim.N, total);
    start = keep;
    env = new sim.Env(start);
    before = stats(start.grid);
    history = [before.wrong];
    policy = makePolicy(chosen());
    if (policy) policy.reset();
    return true;
  }

  function reset() {
    pause();
    env = new sim.Env(start);
    policy = makePolicy(chosen());
    if (policy) policy.reset();
    before = stats(env.state);
    history = [before.wrong];
    shared = [];
    ui.live.hidden = false;
    ui.outcome.hidden = true;
    ui.panel.classList.remove('is-done');
    render();
  }

  function act(action) {
    if (env.done || !commitCustom()) return;
    const was = env.agent.join();
    env.step(action);
    const [x, y] = env.agent;
    const moved = was !== env.agent.join() || action === sim.REDISTRIBUTE;
    shared = !moved ? [] : [[x, y], [x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]
      .filter(([r, c]) => r >= 0 && r < sim.N && c >= 0 && c < sim.N).map(([r, c]) => r * sim.N + c);
    history.push(sim.imbalance(env.state));
    render();
    if (env.done) { pause(); showOutcome(); }
  }

  const stepOnce = () => policy && act(policy.act(env.state, env.agent));

  function play() {
    if (env.done) reset();
    if (!commitCustom()) return;
    ui.play.textContent = 'Pause';
    const tick = () => { stepOnce(); if (!env.done) timer = setTimeout(tick, 1000 / ui.speed.value); };
    timer = setTimeout(tick, 0);
  }
  function pause() { clearTimeout(timer); timer = null; ui.play.textContent = 'Play'; }

  function shade(v, fair) {
    const d = v - fair, atFair = v >= Math.floor(fair) && v <= Math.ceil(fair), scale = Math.max(fair, 1);
    const t = atFair ? 0 : d > 0 ? 0.3 + 0.7 * Math.min(1, d / scale) : 0.2 + 0.3 * Math.min(1, -d / scale);
    return { kind: atFair ? '' : d > 0 ? ' above' : ' below', t };
  }

  function render() {
    const n = sim.N, fair = sum(env.state) / env.state.length, edit = editing();
    ui.board.classList.toggle('editing', edit);
    env.state.forEach((v, i) => {
      const { kind, t } = shade(v, fair), cell = cells[i];
      cell.className = 'cell' + kind + (t > 0.6 ? ' strong' : '') +
        (i === env.agent[0] * n + env.agent[1] ? ' agent' : '') + (shared.includes(i) ? ' shared' : '');
      cell.style.setProperty('--t', t.toFixed(2));
      if (edit) {
        let input = cell.querySelector('input');
        if (!input) {
          input = document.createElement('input');
          Object.assign(input, { type: 'text', inputMode: 'numeric', maxLength: 3, autocomplete: 'off' });
          input.setAttribute('aria-label', `School in row ${Math.floor(i / n) + 1}, column ${(i % n) + 1}`);
          input.addEventListener('input', () => { input.value = input.value.replace(/\D/g, ''); editCell(i, +input.value); });
          input.addEventListener('change', () => render());
          cell.replaceChildren(input);
        }
        if (document.activeElement !== input) input.value = v;
      } else {
        cell.textContent = v;
      }
    });
    ui.total.disabled = custom();
    ui.startHint.textContent = edit ? 'Type into each school; double-click one to start the agent there.'
      : 'Choose "Your own grid" to place the units yourself.';
    ui.board.setAttribute('aria-label', `Grid of ${n * n} schools, agent at row ${env.agent[0] + 1}, column ` +
      `${env.agent[1] + 1}. Resources by row: ${Array.from({ length: n }, (_, r) => env.state.slice(r * n, r * n + n).join(' ')).join('; ')}`);
    renderStats();
    document.querySelectorAll('#step, .pad button').forEach((b) => { b.disabled = env.done; });
  }

  function renderStats() {
    const now = stats(env.state);
    $('r-steps').textContent = env.steps;
    $('r-limit').textContent = `of ${sim.MAX_STEPS} at most`;
    $('r-gap').textContent = now.richest - now.lowest;
    $('r-fair').textContent = now.atFair;
    $('r-fair-of').textContent = `of ${sim.N * sim.N}, was ${before.atFair}`;
    drawTrace();
    ui.status.textContent = statusText();
  }

  function statusText() {
    const who = chosen();
    if (env.done) return 'Finished.';
    if (editing()) return `Your grid shares ${sum(env.state)} units. Press Play when it's ready.`;
    if (env.steps) return who === 'you' ? 'Keep going: every school needs to end within one unit of the others.' : `${NAMES[who]} is sharing out the units.`;
    return who === 'you' ? 'Make your first move with the arrow keys, or the buttons above.' : 'Press Play to watch, or Step to go one move at a time.';
  }

  function drawTrace() {
    const max = Math.max(1, history[0]), n = Math.max(history.length - 1, 1);
    const pts = history.map((v, i) => `${((i / n) * 320).toFixed(1)},${(70 - (v / max) * 66).toFixed(1)}`).join(' ');
    ui.trace.innerHTML = `<line x1="0" y1="70" x2="320" y2="70"/><polyline points="${pts}"/>`;
  }

  function showOutcome() {
    const after = stats(env.state), who = chosen(), n2 = sim.N * sim.N, done = env.terminated;
    $('outcome-title').textContent = done ? `${who === 'you' ? 'You balanced the grid' : 'Balanced'} in ${env.steps} steps`
      : `Not balanced after ${env.steps} steps`;
    const holds = after.lowest === after.richest ? `${after.richest}` : `${after.lowest} or ${after.richest}`;
    $('outcome-text').textContent = `At the start, ${before.empty} of ${n2} schools had nothing and the richest held ` +
      `${before.richest} units. ` + (done ? `Now every school holds ${holds}.`
      : `${after.below} ${after.below === 1 ? 'school is' : 'schools are'} still below their share, and the richest holds ${after.richest}.`);
    $('o-steps').textContent = env.steps;
    $('o-steps-note').textContent = `limit ${sim.MAX_STEPS}`;
    $('o-fair').textContent = `${after.atFair}/${n2}`;
    $('o-fair-note').textContent = `was ${before.atFair}`;
    $('o-rich').textContent = after.richest;
    $('o-rich-note').textContent = `was ${before.richest}`;
    $('o-gini').textContent = after.gini.toFixed(2);
    $('o-gini-note').textContent = `was ${before.gini.toFixed(2)}`;

    const rows = ['neediest', 'even', 'ppo', 'random'].filter((k) => k !== who && makePolicy(k))
      .map((k) => [k, sim.rollout(makePolicy(k), start)]);
    rows.push([who, { balanced: done, steps: env.steps }]);
    rows.sort((a, b) => (b[1].balanced - a[1].balanced) || (a[1].steps - b[1].steps));
    $('compare').innerHTML = rows.map(([k, r]) => `<tr${k === who ? ' class="is-chosen"' : ''}><td>${NAMES[k]}` +
      `${k === who ? '<span class="tag">this run</span>' : ''}</td><td>${r.balanced ? 'Balanced' : 'Not balanced'}</td>` +
      `<td class="num">${r.steps}</td><td class="num">${k === who ? '' :
      `<button class="link" type="button" data-watch="${k}">Watch</button>`}</td></tr>`).join('');
    ui.live.hidden = true;
    ui.outcome.hidden = false;
    ui.panel.classList.add('is-done');
  }

  function showHint() {
    const why = ppo ? '' : sim.N !== 5 ? ' The PPO agent only plays 25-school grids, the size it was trained on.'
      : ' The PPO agent could not be loaded.';
    $('policy-hint').textContent = HINTS[chosen()] + why;
  }

  function onPolicy() {
    const manual = chosen() === 'you';
    ui.manual.hidden = !manual;
    if (manual) document.activeElement.blur();
    document.querySelectorAll('.auto-controls').forEach((el) => { el.hidden = manual; });
    showHint();
    reset();
  }

  async function load() {
    const get = (p) => fetch(p).then((r) => { if (!r.ok) throw new Error(p); return r.json(); });
    try {
      const [grids, spec] = await Promise.all([get('data/test-grids.json'), get('data/ppo-policy.json')]);
      tests = grids.grids; ppoSpec = spec;
    } catch (e) {
      tests = []; ppoSpec = null;
    }
    $('setup').addEventListener('submit', (e) => e.preventDefault());
    [ui.size, ui.total].forEach((el) => el.addEventListener('change', applySettings));
    document.querySelectorAll('input[name="policy"]').forEach((el) => el.addEventListener('change', onPolicy));
    ui.start.addEventListener('change', () => {
      if (ui.start.value === 'custom') { start = { grid: env.state.slice(), agent: env.agent.slice() }; reset(); return; }
      ui.total.disabled = false;
      if (ui.start.value !== 'random') setStart(tests[ui.start.value]); else reset();
    });
    $('new-grid').addEventListener('click', randomGrid);
    $('step').addEventListener('click', () => { pause(); stepOnce(); });
    ui.play.addEventListener('click', () => (timer ? pause() : play()));
    $('reset').addEventListener('click', reset);
    $('reset-manual').addEventListener('click', reset);
    $('again').addEventListener('click', () => { reset(); if (chosen() !== 'you') play(); });
    $('fresh').addEventListener('click', randomGrid);
    $('change').addEventListener('click', reset);
    $('compare').addEventListener('click', (e) => {
      const k = e.target.dataset.watch;
      if (!k) return;
      $(`p-${k}`).checked = true;
      onPolicy();
      play();
    });
    ui.speed.addEventListener('input', () => { $('speed-out').textContent = `${ui.speed.value} steps a second`; });
    ui.manual.querySelectorAll('[data-action]').forEach((b) => b.addEventListener('click', () => act(+b.dataset.action)));
    document.addEventListener('keydown', (e) => {
      const key = e.key.length === 1 ? e.key.toLowerCase() : e.key, action = KEYS[key], tag = e.target.tagName;
      if (chosen() !== 'you' || action === undefined || e.altKey || e.ctrlKey || e.metaKey) return;
      if (tag === 'SELECT' || tag === 'INPUT' || (tag === 'BUTTON' && key === ' ')) return;
      e.preventDefault();
      act(action);
    });
    applySettings();
  }

  load();

  // Appearance: Auto follows the system; Light and Dark are remembered on this device.
  const MODES = ['auto', 'light', 'dark'], TEXT = { auto: 'Auto', light: 'Light', dark: 'Dark' };
  const SAY = { auto: 'matches your system', light: 'light', dark: 'dark' };
  function setTheme(mode) {
    const root = document.documentElement;
    if (mode === 'auto') delete root.dataset.theme; else root.dataset.theme = mode;
    try { if (mode === 'auto') localStorage.removeItem('theme'); else localStorage.setItem('theme', mode); } catch (e) { /* private window */ }
    $('theme').dataset.mode = mode;
    $('theme-label').textContent = TEXT[mode];
    $('theme').setAttribute('aria-label', `Appearance: ${SAY[mode]}. Click to change.`);
  }
  setTheme(document.documentElement.dataset.theme || 'auto');
  $('theme').addEventListener('click', () => setTheme(MODES[(MODES.indexOf($('theme').dataset.mode) + 1) % 3]));

  let idleTimer;
  const wake = () => {
    document.body.classList.remove('is-idle');
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => document.body.classList.add('is-idle'), 3000);
  };
  ['pointermove', 'pointerdown', 'keydown', 'wheel', 'touchstart', 'focusin'].forEach((type) =>
    window.addEventListener(type, wake, { passive: true }));
  wake();
})();
