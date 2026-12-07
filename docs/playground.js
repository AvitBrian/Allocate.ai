(function () {
  const A = window.Allocate, $ = (id) => document.getElementById(id);
  const NAMES = { neediest: 'Neediest-first', even: 'Even-split sweep', ppo: 'PPO agent', random: 'Random', you: 'You' };
  const KEYS = { ArrowUp: 0, w: 0, ArrowDown: 1, s: 1, ArrowLeft: 2, a: 2, ArrowRight: 3, d: 3, ' ': 4 };
  const ui = { board: $('board'), policy: $('policy'), start: $('start'), play: $('play'), speed: $('speed'),
    status: $('status'), trace: $('trace'), manual: document.querySelector('.manual') };
  let tests = [], ppo = null, start = null, env = null, policy = null, history = [], shared = [], timer = null;
  let compare = null;

  const cells = Array.from({ length: A.N * A.N }, () => ui.board.appendChild(document.createElement('div')));

  function makePolicy(name) {
    if (name === 'neediest') return new A.NeediestFirst();
    if (name === 'even') return new A.EvenSplit();
    if (name === 'ppo') return ppo;
    if (name === 'random') return new A.RandomPolicy(A.rng(Date.now()));
    return null;
  }

  // Steps each built-in policy needs on the current starting grid, worked out once per grid.
  function builtInResults() {
    if (!compare) compare = ['neediest', 'even', 'ppo'].map((k) => [k, A.rollout(makePolicy(k), start)]);
    return compare;
  }

  function reset() {
    pause();
    env = new A.Env(start);
    policy = makePolicy(ui.policy.value);
    if (policy) policy.reset();
    history = [A.imbalance(env.state)];
    shared = [];
    render();
  }

  function act(action) {
    if (env.done) return;
    const before = env.agent.join();
    env.step(action);
    const [x, y] = env.agent;
    const moved = before !== env.agent.join() || action === A.REDISTRIBUTE;
    shared = !moved ? [] : [[x, y], [x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]
      .filter(([r, c]) => r >= 0 && r < A.N && c >= 0 && c < A.N).map(([r, c]) => r * A.N + c);
    history.push(A.imbalance(env.state));
    render();
    if (env.done) pause();
  }

  const stepOnce = () => policy && act(policy.act(env.state, env.agent));

  function play() {
    if (env.done) reset();
    ui.play.textContent = 'Pause';
    const tick = () => { stepOnce(); if (!env.done) timer = setTimeout(tick, 1000 / ui.speed.value); };
    tick();
  }
  function pause() { clearTimeout(timer); timer = null; ui.play.textContent = 'Play'; }

  function render() {
    const fair = env.total / (A.N * A.N);
    env.state.forEach((v, i) => {
      const d = v - fair, t = d > 0 ? Math.min(1, 0.25 + d / 10) : Math.min(1, -d / fair);
      const cell = cells[i], here = i === env.agent[0] * A.N + env.agent[1];
      cell.className = 'cell' + (d > 0 ? ' above' : d < 0 ? ' below' : '') + (t > 0.6 ? ' strong' : '') +
        (here ? ' agent' : '') + (shared.includes(i) ? ' shared' : '');
      cell.style.setProperty('--t', d === 0 ? 0 : t.toFixed(2));
      cell.textContent = v;
    });
    const imb = A.imbalance(env.state);
    ui.board.setAttribute('aria-label', `Grid of schools, agent at row ${env.agent[0] + 1}, column ${env.agent[1] + 1}. ` +
      `Resources by row: ${Array.from({ length: A.N }, (_, r) => env.state.slice(r * A.N, r * A.N + A.N).join(' ')).join('; ')}`);
    $('r-steps').textContent = env.steps;
    $('r-imbalance').textContent = imb % 1 ? imb.toFixed(1) : imb;
    $('r-gini').textContent = A.gini(env.state).toFixed(3);
    $('r-return').textContent = env.ret.toFixed(2);
    drawTrace();
    ui.status.textContent = statusText(imb);
    document.querySelectorAll('#step, .pad button').forEach((b) => { b.disabled = env.done; });
  }

  function statusText(imb) {
    const who = ui.policy.value;
    if (env.steps && !env.done) return who === 'you' ? 'Keep going.' : `${NAMES[who]} is balancing the grid.`;
    if (!env.done) return `${imb} ${imb === 1 ? 'unit sits' : 'units sit'} in the wrong school. ${who === 'you' ? 'Make your first move.' : 'Press Play or Step.'}`;
    const count = (done, n, i) => (done ? n + (i ? '' : ' steps') : 'not balanced in 500 steps');
    const parts = builtInResults().map(([k, r], i) => `${NAMES[k]}: ${count(r.balanced, r.steps, i)}`);
    if (who === 'you' || who === 'random') parts.push(`${who === 'you' ? 'you' : 'this random run'}: ${count(env.terminated, env.steps, 1)}`);
    const head = env.terminated ? `Balanced in ${env.steps} steps.` : `Stopped at the 500-step limit with ${imb} ${imb === 1 ? 'unit' : 'units'} still in the wrong school.`;
    return `${head} On this grid: ${parts.join(', ')}.`;
  }

  function drawTrace() {
    const max = Math.max(1, history[0]), n = Math.max(history.length - 1, 1);
    const pts = history.map((v, i) => `${((i / n) * 300).toFixed(1)},${(62 - (v / max) * 60).toFixed(1)}`).join(' ');
    ui.trace.innerHTML = `<line x1="0" y1="62" x2="300" y2="62"/><polyline points="${pts}"/>`;
  }

  function setStart(s, custom) {
    start = s; compare = null;
    const old = ui.start.querySelector('[value="random"]');
    if (old) old.remove();
    if (custom) ui.start.prepend(new Option('Random grid', 'random', true, true));
    reset();
  }

  function onPolicy() {
    const manual = ui.policy.value === 'you';
    ui.manual.hidden = !manual;
    document.querySelectorAll('.auto-controls').forEach((el) => { el.hidden = manual; });
    reset();
  }

  async function load() {
    const get = (p) => fetch(p).then((r) => { if (!r.ok) throw new Error(p); return r.json(); });
    try {
      const [grids, spec] = await Promise.all([get('data/test-grids.json'), get('data/ppo-policy.json')]);
      tests = grids.grids; ppo = new A.PPOPolicy(spec);
    } catch (e) {
      ui.status.textContent = 'The grid data could not be loaded. Open this page through a web server, not as a local file.';
      return;
    }
    tests.forEach((g, i) => ui.start.add(new Option(`Test grid #${i} (seed ${g.seed})`, i)));
    ui.policy.addEventListener('change', onPolicy);
    ui.start.addEventListener('change', () => ui.start.value !== 'random' && setStart(tests[ui.start.value]));
    $('new-grid').addEventListener('click', () => setStart(A.randomStart(A.rng(Date.now())), true));
    $('step').addEventListener('click', () => { pause(); stepOnce(); });
    ui.play.addEventListener('click', () => (timer ? pause() : play()));
    $('reset').addEventListener('click', reset);
    $('reset-manual').addEventListener('click', reset);
    ui.speed.addEventListener('input', () => { $('speed-out').textContent = ui.speed.value; });
    ui.manual.querySelectorAll('[data-action]').forEach((b) => b.addEventListener('click', () => act(+b.dataset.action)));
    document.addEventListener('keydown', (e) => {
      const key = e.key.length === 1 ? e.key.toLowerCase() : e.key, action = KEYS[key];
      const tag = e.target.tagName;
      if (ui.policy.value !== 'you' || action === undefined || e.altKey || e.ctrlKey || e.metaKey) return;
      if (tag === 'SELECT' || tag === 'INPUT' || (tag === 'BUTTON' && key === ' ')) return;
      e.preventDefault();
      act(action);
    });
    start = tests[0];
    onPolicy();
  }

  load();
})();
