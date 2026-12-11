// The playground: set up a grid, let a policy (or you) share out the units, and see the transfer plan.
// The environment and policies live in allocate.js, the plan maths in plan.js.
(function () {
  const $ = (id) => document.getElementById(id);
  const Plan = window.AllocatePlan;

  const NAMES = {
    neediest: 'Neediest-first', even: 'Even-split sweep', ppo: 'PPO agent', random: 'Random', you: 'You',
  };
  const HINTS = {
    neediest: 'Hand-written. Takes the move that lowers the imbalance most.',
    even: 'Hand-written. Sweeps the grid row by row, sharing as it goes.',
    ppo: 'Trained with reinforcement learning on 25-school grids.',
    random: 'A random move every step.',
    you: 'Move with the arrow keys or W A S D; Space shares where you stand.',
  };
  const KEYS = { ArrowUp: 0, w: 0, ArrowDown: 1, s: 1, ArrowLeft: 2, a: 2, ArrowRight: 3, d: 3, ' ': 4 };
  const SHOWN_IN_PLAN = 8;

  const ui = {
    panel: document.querySelector('.panel'),
    board: $('board'),
    size: $('size'),
    total: $('total'),
    start: $('start'),
    startHint: $('start-hint'),
    play: $('play-btn'),
    speed: $('speed'),
    status: $('status'),
    trace: $('trace'),
    live: $('live'),
    outcome: $('outcome'),
    manual: document.querySelector('.manual'),
  };

  let sim = window.Allocate;
  let tests = [];
  let ppoSpec = null;
  let ppo = null;
  let cells = [];
  let miniCells = [];

  let start = null;      // { grid, agent } the run starts from
  let before = null;     // stats of the starting grid
  let env = null;
  let policy = null;
  let history = [];      // imbalance after every step, for the trace
  let shared = [];       // squares that just shared units, outlined on the board
  let timer = null;
  let handedOn = 0;      // how many times a unit was passed to a neighbour this run

  let names = null;      // place names when a list is loaded, in grid order
  let plan = null;
  let sortKey = 'change';
  let pointedRow = null;

  const chosen = () => document.querySelector('input[name="policy"]:checked').value;
  const isCustom = () => ui.start.value === 'custom';
  const isEditing = () => isCustom() && env && env.steps === 0 && !timer;
  const sum = (grid) => grid.reduce((total, units) => total + units, 0);
  const format = (value) => (Number.isInteger(value) ? String(value) : value.toFixed(1));
  const label = (index) => Plan.label(index, sim.N);
  const placeName = (index) => (names ? `${label(index)} ${names[index]}` : label(index));

  function clamp(value, low, high, fallback) {
    if (!Number.isFinite(value)) return fallback;
    return Math.min(high, Math.max(low, Math.round(value)));
  }

  function escapeHtml(text) {
    const replacements = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
    return String(text).replace(/[&<>"]/g, (char) => replacements[char]);
  }

  function makePolicy(name) {
    if (name === 'neediest') return new sim.NeediestFirst();
    if (name === 'even') return new sim.EvenSplit();
    if (name === 'ppo') return ppo;
    if (name === 'random') return new sim.RandomPolicy(sim.rng(Date.now()));
    return null;
  }

  function stats(grid) {
    const fair = sum(grid) / grid.length;
    const low = Math.floor(fair);
    const high = Math.ceil(fair);
    return {
      fair,
      atFair: grid.filter((units) => units >= low && units <= high).length,
      below: grid.filter((units) => units < low).length,
      empty: grid.filter((units) => units === 0).length,
      richest: Math.max(...grid),
      lowest: Math.min(...grid),
      wrong: sim.imbalance(grid),
      gini: sim.gini(grid),
    };
  }

  // ---- Setting up a grid ----

  // The engine for an n x n grid sharing `total` units. The PPO agent only plays 25 schools.
  function useEngine(side, total) {
    sim = window.Allocate.create(side, total);
    ppo = side === 5 && ppoSpec ? new sim.PPOPolicy(ppoSpec) : null;
    ui.total.value = total;
    $('size-unit').textContent = `${side * side} schools`;
    $('total-hint').textContent = `Fair share: ${format(total / (side * side))} per school`;

    const ppoInput = $('p-ppo');
    ppoInput.disabled = !ppo;
    if (ppoInput.disabled && ppoInput.checked) $('p-neediest').checked = true;
    showHint();
  }

  function axisLabels(container, side, text) {
    const labels = Array.from({ length: side }, (_, i) => {
      const span = document.createElement('span');
      span.textContent = text(i);
      return span;
    });
    container.replaceChildren(...labels);
  }

  function buildGrid(board, frame, columns, rows, side) {
    board.style.setProperty('--n', side);
    frame.style.setProperty('--n', side);
    axisLabels(columns, side, (i) => i + 1);
    axisLabels(rows, side, (i) => String.fromCharCode(65 + i));
    const squares = Array.from({ length: side * side }, () => document.createElement('div'));
    board.replaceChildren(...squares);
    return squares;
  }

  function applySettings() {
    const side = clamp(Number(ui.size.value), 3, 10, sim.N);
    const total = clamp(Number(ui.total.value), 1, 5000, sim.TOTAL);
    ui.size.value = side;
    useEngine(side, total);
    names = null;

    cells = buildGrid(ui.board, ui.board.parentElement, $('cols'), $('rows'), side);
    cells.forEach((cell, index) => cell.addEventListener('dblclick', () => moveAgent(index)));
    miniCells = buildGrid($('mini'), $('mini-frame'), $('mini-cols'), $('mini-rows'), side);

    ui.start.replaceChildren();
    const usesTestGrids = side === 5 && total === 50 && tests.length > 0;
    if (usesTestGrids) {
      tests.forEach((_, i) => ui.start.add(new Option(`Test grid #${i}`, i)));
    }
    ui.start.add(new Option('Your own grid', 'custom'));
    ui.start.add(new Option('Upload a list…', 'upload'));
    if (usesTestGrids) setStart(tests[0]);
    else randomGrid();
    onPolicy();
  }

  function setStart(next) {
    start = { grid: next.grid.slice(), agent: next.agent.slice() };
    reset();
  }

  // Put a one-off choice (a random grid, a loaded list) at the top of the starting-grid menu.
  function showStartChoice(value, text) {
    ui.start.querySelector('[value="random"]')?.remove();
    ui.start.querySelector('[value="list"]')?.remove();
    ui.start.prepend(new Option(text, value, true, true));
  }

  function randomGrid() {
    const seed = Math.floor(Math.random() * 1e6);
    names = null;
    showStartChoice('random', `Random grid ${seed}`);
    ui.total.disabled = false;
    setStart(sim.randomStart(sim.rng(seed)));
  }

  // ---- Your own grid: the board becomes inputs, and the total follows what you type ----

  function editCell(index, value) {
    start.grid[index] = clamp(value, 0, 999, 0);
    env = new sim.Env(start);
    $('total-hint').textContent = `Fair share: ${format(sum(start.grid) / start.grid.length)} per school`;
    ui.total.value = sum(start.grid);
    before = stats(start.grid);
    render();
    renderPlan();
  }

  function moveAgent(index) {
    if (!isEditing()) return;
    start.agent = [Math.floor(index / sim.N), index % sim.N];
    reset();
  }

  // Before the first step of a custom grid, rebuild the engine for the total that was typed.
  function commitCustom() {
    if (!isEditing()) return true;
    const total = sum(start.grid);
    if (total < 1) {
      ui.status.textContent = 'Give at least one school a unit first.';
      return false;
    }
    const typed = start;
    useEngine(sim.N, total);
    start = typed;
    env = new sim.Env(start);
    before = stats(start.grid);
    history = [before.wrong];
    policy = makePolicy(chosen());
    if (policy) policy.reset();
    return true;
  }

  // ---- A list of places ----

  function useList(places, title) {
    const side = Plan.sideFor(places.length);
    ui.size.value = side;
    ui.total.value = sum(places.map((place) => place.units));
    applySettings();
    names = places.map((place) => place.name);
    showStartChoice('list', title);
    setStart({ grid: places.map((place) => place.units), agent: [0, 0] });
  }

  async function loadFile(file) {
    const result = Plan.readPlaces(await file.text());
    if (result.error) {
      ui.startHint.textContent = result.error;
      return;
    }
    $('upload').hidden = true;
    useList(result.places, `${file.name} (${result.places.length} places)`);
  }

  async function loadSample() {
    const response = await fetch('data/sample-places.csv');
    const result = Plan.readPlaces(await response.text());
    if (result.error) {
      ui.startHint.textContent = 'The sample list could not be loaded.';
      return;
    }
    $('upload').hidden = true;
    useList(result.places, `Sample list (${result.places.length} schools)`);
  }

  function onStartChange() {
    const value = ui.start.value;
    $('upload').hidden = value !== 'upload';
    if (value === 'upload') {
      ui.startHint.textContent = 'One row per place: name, units. 9, 16, 25… up to 100 places.';
      return;
    }
    if (value === 'list') return;

    names = null;
    if (value === 'custom') {
      start = { grid: env.state.slice(), agent: env.agent.slice() };
      reset();
      return;
    }
    ui.total.disabled = false;
    if (value === 'random') reset();
    else setStart(tests[value]);
  }

  // ---- Running ----

  function reset() {
    pause();
    env = new sim.Env(start);
    policy = makePolicy(chosen());
    if (policy) policy.reset();
    before = stats(env.state);
    history = [before.wrong];
    shared = [];
    handedOn = 0;
    ui.live.hidden = false;
    ui.outcome.hidden = true;
    ui.panel.classList.remove('is-done');
    render();
    renderPlan();
  }

  function neighbourhood(row, column) {
    const squares = [[row, column], [row - 1, column], [row + 1, column], [row, column - 1], [row, column + 1]];
    return squares
      .filter(([r, c]) => r >= 0 && r < sim.N && c >= 0 && c < sim.N)
      .map(([r, c]) => r * sim.N + c);
  }

  function act(action) {
    if (env.done || !commitCustom()) return;
    const wasAt = env.agent.join();
    const previous = env.state.slice();
    env.step(action);

    env.state.forEach((units, index) => {
      handedOn += Math.max(0, units - previous[index]);
    });
    const moved = wasAt !== env.agent.join() || action === sim.REDISTRIBUTE;
    shared = moved ? neighbourhood(env.agent[0], env.agent[1]) : [];
    history.push(sim.imbalance(env.state));

    render();
    if (env.done) {
      pause();
      showOutcome();
    }
  }

  function stepOnce() {
    if (policy) act(policy.act(env.state, env.agent));
  }

  function play() {
    if (env.done) reset();
    if (!commitCustom()) return;
    ui.play.textContent = 'Pause';
    const tick = () => {
      stepOnce();
      if (!env.done) timer = setTimeout(tick, 1000 / ui.speed.value);
    };
    timer = setTimeout(tick, 0);
  }

  function pause() {
    clearTimeout(timer);
    timer = null;
    ui.play.textContent = 'Play';
  }

  // ---- Drawing the board ----

  // How strongly to colour a square: white at the fair share, deeper blue above it, red below it.
  function shade(units, fair) {
    const atFair = units >= Math.floor(fair) && units <= Math.ceil(fair);
    if (atFair) return { kind: '', strength: 0 };
    const scale = Math.max(fair, 1);
    if (units > fair) {
      return { kind: 'above', strength: 0.3 + 0.7 * Math.min(1, (units - fair) / scale) };
    }
    return { kind: 'below', strength: 0.2 + 0.3 * Math.min(1, (fair - units) / scale) };
  }

  function paintCell(cell, units, fair, extraClasses = []) {
    const { kind, strength } = shade(units, fair);
    const classes = ['cell'];
    if (kind) classes.push(kind);
    if (strength > 0.6) classes.push('strong');
    cell.className = classes.concat(extraClasses).join(' ');
    cell.style.setProperty('--t', strength.toFixed(2));
  }

  function cellInput(cell, index) {
    const existing = cell.querySelector('input');
    if (existing) return existing;
    const input = document.createElement('input');
    Object.assign(input, { type: 'text', inputMode: 'numeric', maxLength: 3, autocomplete: 'off' });
    input.setAttribute('aria-label', `School ${label(index)}`);
    input.addEventListener('input', () => {
      input.value = input.value.replace(/\D/g, '');
      editCell(index, Number(input.value));
    });
    input.addEventListener('change', render);
    cell.replaceChildren(input);
    return input;
  }

  function boardDescription() {
    const side = sim.N;
    const rows = Array.from({ length: side }, (_, r) => env.state.slice(r * side, r * side + side).join(' '));
    const [row, column] = env.agent;
    return `Grid of ${side * side} schools, agent at ${label(row * side + column)}. ` +
      `Resources by row: ${rows.join('; ')}`;
  }

  function startHintText(editing) {
    if (editing) return 'Type into each school; double-click one to start the agent there.';
    if (names) {
      return 'Hover a square to see which place it is. Each one is listed by its label in the plan below.';
    }
    return 'Choose "Your own grid" to place the units yourself, or "Upload a list…" to use your own places.';
  }

  function render() {
    const side = sim.N;
    const fair = sum(env.state) / env.state.length;
    const editing = isEditing();
    const agentIndex = env.agent[0] * side + env.agent[1];
    ui.board.classList.toggle('editing', editing);

    env.state.forEach((units, index) => {
      const cell = cells[index];
      const extra = [];
      if (index === agentIndex) extra.push('agent');
      if (shared.includes(index)) extra.push('shared');
      paintCell(cell, units, fair, extra);
      cell.title = `${placeName(index)}: ${units} units`;

      if (editing) {
        const input = cellInput(cell, index);
        if (document.activeElement !== input) input.value = units;
      } else {
        cell.textContent = units;
      }
    });

    ui.total.disabled = isCustom();
    if (ui.start.value !== 'upload') ui.startHint.textContent = startHintText(editing);
    ui.board.setAttribute('aria-label', boardDescription());
    renderStats();
    document.querySelectorAll('#step, .pad button').forEach((button) => {
      button.disabled = env.done;
    });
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
    if (isEditing()) return `Your grid shares ${sum(env.state)} units. Press Play when it's ready.`;
    if (env.steps > 0) {
      if (who === 'you') return 'Keep going: every school needs to end within one unit of the others.';
      return `${NAMES[who]} is sharing out the units.`;
    }
    if (who === 'you') return 'Make your first move with the arrow keys, or the buttons above.';
    return 'Press Play to watch, or Step to go one move at a time.';
  }

  function drawTrace() {
    const highest = Math.max(1, history[0]);
    const steps = Math.max(history.length - 1, 1);
    const points = history.map((value, i) => {
      const x = (i / steps) * 320;
      const y = 70 - (value / highest) * 66;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    ui.trace.innerHTML = `<line x1="0" y1="70" x2="320" y2="70"/><polyline points="${points.join(' ')}"/>`;
  }

  // ---- The outcome of a run ----

  function outcomeText(after, balanced) {
    const squares = sim.N * sim.N;
    const startText = `At the start, ${before.empty} of ${squares} schools had nothing ` +
      `and the richest held ${before.richest} units. `;
    if (balanced) {
      const holds = after.lowest === after.richest ? `${after.richest}` : `${after.lowest} or ${after.richest}`;
      return `${startText}Now every school holds ${holds}.`;
    }
    const schools = after.below === 1 ? 'school is' : 'schools are';
    return `${startText}${after.below} ${schools} still below their share, ` +
      `and the richest holds ${after.richest}.`;
  }

  function compareRow(key, result, who) {
    const isThisRun = key === who;
    const name = isThisRun ? `${NAMES[key]}<span class="tag">this run</span>` : NAMES[key];
    const watch = isThisRun ? '' : `<button class="link" type="button" data-watch="${key}">Watch</button>`;
    return `<tr${isThisRun ? ' class="is-chosen"' : ''}>` +
      `<td>${name}</td>` +
      `<td>${result.balanced ? 'Balanced' : 'Not balanced'}</td>` +
      `<td class="num">${result.steps}</td>` +
      `<td class="num">${watch}</td></tr>`;
  }

  function showOutcome() {
    const after = stats(env.state);
    const who = chosen();
    const squares = sim.N * sim.N;
    const balanced = env.terminated;

    const whoDidIt = who === 'you' ? 'You balanced the grid' : 'Balanced';
    $('outcome-title').textContent = balanced
      ? `${whoDidIt} in ${env.steps} steps`
      : `Not balanced after ${env.steps} steps`;
    $('outcome-text').textContent = outcomeText(after, balanced);
    $('o-steps').textContent = env.steps;
    $('o-steps-note').textContent = `limit ${sim.MAX_STEPS}`;
    $('o-fair').textContent = `${after.atFair}/${squares}`;
    $('o-fair-note').textContent = `was ${before.atFair}`;
    $('o-rich').textContent = after.richest;
    $('o-rich-note').textContent = `was ${before.richest}`;
    $('o-gini').textContent = after.gini.toFixed(2);
    $('o-gini-note').textContent = `was ${before.gini.toFixed(2)}`;

    const others = ['neediest', 'even', 'ppo', 'random'].filter((key) => key !== who && makePolicy(key));
    const results = others.map((key) => [key, sim.rollout(makePolicy(key), start)]);
    results.push([who, { balanced, steps: env.steps }]);
    results.sort((a, b) => (b[1].balanced - a[1].balanced) || (a[1].steps - b[1].steps));
    $('compare').innerHTML = results.map(([key, result]) => compareRow(key, result, who)).join('');

    if (plan.unitSteps > 0) {
      $('plan-effort').textContent = `${NAMES[who]} passed a unit to a neighbour ${handedOn} times. ` +
        `Following the plan directly takes ${plan.unitSteps}.`;
    }
    ui.live.hidden = true;
    ui.outcome.hidden = false;
    ui.panel.classList.add('is-done');
  }

  // ---- The transfer plan ----

  function placeHtml(index) {
    const name = names ? `<span>${escapeHtml(names[index])}</span>` : '';
    return `<span class="place"><span class="code">${label(index)}</span>${name}</span>`;
  }

  const changeAt = (index) => plan.target[index] - start.grid[index];

  // "+4" for a place that receives units, "−4" for one that gives them.
  function signed(change) {
    if (change > 0) return `+${change}`;
    if (change < 0) return `−${-change}`;
    return '';
  }

  function changeHtml(change) {
    if (change > 0) return `<span class="delta need">${signed(change)}</span>`;
    if (change < 0) return `<span class="delta give">${signed(change)}</span>`;
    return '<span class="delta none">–</span>';
  }

  function describeChange(change) {
    if (change > 0) return `receives ${change}`;
    if (change < 0) return `gives ${-change}`;
    return 'keeps what it has';
  }

  const SORTS = {
    place: (a, b) => a - b,
    now: (a, b) => start.grid[b] - start.grid[a] || a - b,
    after: (a, b) => plan.target[b] - plan.target[a] || a - b,
    change: (a, b) => changeAt(b) - changeAt(a) || a - b,
  };

  function renderPlaces() {
    const order = start.grid.map((_, index) => index).sort(SORTS[sortKey]);
    $('places').innerHTML = order.map((index) => `<tr data-cell="${index}">` +
      `<td>${placeHtml(index)}</td>` +
      `<td class="num">${start.grid[index]}</td>` +
      `<td class="num">${plan.target[index]}</td>` +
      `<td class="num">${changeHtml(changeAt(index))}</td></tr>`).join('');

    document.querySelectorAll('.sort').forEach((button) => {
      const isOn = button.dataset.sort === sortKey;
      button.classList.toggle('is-on', isOn);
      if (isOn) button.setAttribute('aria-sort', 'descending');
      else button.removeAttribute('aria-sort');
    });
  }

  function renderTransfers() {
    if (plan.moves.length === 0) {
      $('transfers').innerHTML = '<tr><td colspan="5" class="muted">No transfers needed.</td></tr>';
      return;
    }
    $('transfers').innerHTML = plan.moves.map((move, i) => `<tr data-move="${i}">` +
      `<td class="num">${i + 1}</td>` +
      `<td>${placeHtml(move.from)}</td>` +
      `<td>${placeHtml(move.to)}</td>` +
      `<td class="num">${move.units}</td>` +
      `<td class="num">${move.steps}</td></tr>`).join('');
  }

  function planSummary() {
    if (plan.unitsMoved === 0) return 'This grid is already balanced: nothing needs to move.';
    const low = Math.min(...plan.target);
    const high = Math.max(...plan.target);
    const ends = low === high ? `${low}` : `${low} or ${high}`;
    const places = names ? 'places' : 'schools';
    const unitWord = high === 1 ? 'unit' : 'units';
    return `To leave all ${start.grid.length} ${places} with ${ends} ${unitWord}, ` +
      `move ${plan.unitsMoved} units in ${plan.moves.length} transfers, ${plan.unitSteps} steps in total.`;
  }

  // The plan's own copy of the starting grid, with what each square gives or receives under its number.
  function renderMini() {
    const fair = sum(start.grid) / start.grid.length;
    $('mini').classList.toggle('dense', sim.N > 6);
    start.grid.forEach((units, index) => {
      const cell = miniCells[index];
      const change = changeAt(index);
      paintCell(cell, units, fair);
      // A non-breaking space keeps squares that don't change the same height as the rest.
      cell.innerHTML = `${units}<small>${signed(change) || '&nbsp;'}</small>`;
      cell.title = `${placeName(index)}: has ${units}, ${describeChange(change)}`;
    });
  }

  function renderPlan() {
    plan = Plan.makePlan(start.grid, sim.N);
    $('plan-summary').textContent = planSummary();
    const changes = start.grid.map((_, index) => changeAt(index));
    const receiving = changes.filter((change) => change > 0).length;
    const giving = changes.filter((change) => change < 0).length;
    $('places-note').textContent = `${receiving} receive, ${giving} give`;
    $('transfers-note').textContent = `${plan.moves.length} in all`;
    $('plan-effort').textContent = '';
    renderPlaces();
    renderTransfers();
    renderMini();
    pointAt(null);
  }

  function downloadText(text, filename) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  // ---- Pointing at a row shows it on the small grid ----

  function centreOf(cell, box) {
    const rect = cell.getBoundingClientRect();
    return { x: rect.left - box.left + rect.width / 2, y: rect.top - box.top + rect.height / 2 };
  }

  // A point `distance` along the line from a to b.
  function along(a, b, distance) {
    const length = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    return { x: a.x + ((b.x - a.x) / length) * distance, y: a.y + ((b.y - a.y) / length) * distance };
  }

  function drawArrow(move) {
    const svg = $('arrows');
    const layer = $('arrow');
    if (!move) {
      layer.replaceChildren();
      return;
    }
    const box = svg.getBoundingClientRect();
    svg.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
    const from = centreOf(miniCells[move.from], box);
    const to = centreOf(miniCells[move.to], box);

    // Stop short of both centres so the numbers in the squares stay readable.
    const gap = Math.min(14, Math.hypot(to.x - from.x, to.y - from.y) / 4);
    const tail = along(from, to, gap);
    const head = along(to, from, gap);
    const middle = { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 };
    layer.innerHTML =
      `<line x1="${tail.x}" y1="${tail.y}" x2="${head.x}" y2="${head.y}" marker-end="url(#arrowhead)"/>` +
      `<circle cx="${middle.x}" cy="${middle.y}" r="10"/>` +
      `<text x="${middle.x}" y="${middle.y}">${move.units}</text>`;
  }

  function pointAt(row) {
    if (row === pointedRow) return;
    pointedRow?.classList.remove('is-hot');
    pointedRow = row;
    miniCells.forEach((cell) => cell.classList.remove('ring', 'ring-to'));
    drawArrow(null);
    if (!row) return;

    row.classList.add('is-hot');
    if (row.dataset.cell !== undefined) {
      miniCells[Number(row.dataset.cell)].classList.add('ring');
    }
    if (row.dataset.move !== undefined) {
      const move = plan.moves[Number(row.dataset.move)];
      miniCells[move.from].classList.add('ring');
      miniCells[move.to].classList.add('ring-to');
      drawArrow(move);
    }
  }

  // ---- Policy choice ----

  function showHint() {
    let why = '';
    if (!ppo && sim.N !== 5) why = ' The PPO agent only plays 25-school grids, the size it was trained on.';
    else if (!ppo) why = ' The PPO agent could not be loaded.';
    $('policy-hint').textContent = HINTS[chosen()] + why;
  }

  function onPolicy() {
    const manual = chosen() === 'you';
    ui.manual.hidden = !manual;
    if (manual) document.activeElement.blur();
    document.querySelectorAll('.auto-controls').forEach((element) => {
      element.hidden = manual;
    });
    showHint();
    reset();
  }

  function onKey(event) {
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    const action = KEYS[key];
    const tag = event.target.tagName;
    if (chosen() !== 'you' || action === undefined) return;
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (tag === 'SELECT' || tag === 'INPUT' || (tag === 'BUTTON' && key === ' ')) return;
    event.preventDefault();
    act(action);
  }

  // ---- Start-up ----

  async function loadData() {
    const getJson = async (path) => {
      const response = await fetch(path);
      if (!response.ok) throw new Error(path);
      return response.json();
    };
    try {
      const [grids, spec] = await Promise.all([
        getJson('data/test-grids.json'),
        getJson('data/ppo-policy.json'),
      ]);
      tests = grids.grids;
      ppoSpec = spec;
    } catch (error) {
      // Opened without the data files (for example straight from disk): random grids still work.
      tests = [];
      ppoSpec = null;
    }
  }

  function connect() {
    $('setup').addEventListener('submit', (event) => event.preventDefault());
    ui.size.addEventListener('change', applySettings);
    ui.total.addEventListener('change', applySettings);
    document.querySelectorAll('input[name="policy"]').forEach((input) => {
      input.addEventListener('change', onPolicy);
    });
    ui.start.addEventListener('change', onStartChange);
    $('new-grid').addEventListener('click', randomGrid);
    $('sample-list').addEventListener('click', loadSample);
    $('file').addEventListener('change', async (event) => {
      const [file] = event.target.files;
      if (file) await loadFile(file);
      event.target.value = '';
    });

    $('step').addEventListener('click', () => {
      pause();
      stepOnce();
    });
    ui.play.addEventListener('click', () => (timer ? pause() : play()));
    $('reset').addEventListener('click', reset);
    $('reset-manual').addEventListener('click', reset);
    $('again').addEventListener('click', () => {
      reset();
      if (chosen() !== 'you') play();
    });
    $('fresh').addEventListener('click', randomGrid);
    $('change').addEventListener('click', reset);
    $('compare').addEventListener('click', (event) => {
      const key = event.target.dataset.watch;
      if (!key) return;
      $(`p-${key}`).checked = true;
      onPolicy();
      play();
    });
    ui.speed.addEventListener('input', () => {
      $('speed-out').textContent = `${ui.speed.value} steps a second`;
    });
    ui.manual.querySelectorAll('[data-action]').forEach((button) => {
      button.addEventListener('click', () => act(Number(button.dataset.action)));
    });
    document.addEventListener('keydown', onKey);

    $('download-plan').addEventListener('click', () => {
      downloadText(Plan.planCsv(plan, sim.N, names), 'transfer-plan.csv');
    });
    document.querySelectorAll('.sort').forEach((button) => {
      button.addEventListener('click', () => {
        sortKey = button.dataset.sort;
        renderPlaces();
        pointAt(null);
      });
    });
    ['places', 'transfers'].forEach((id) => {
      $(id).addEventListener('pointerover', (event) => pointAt(event.target.closest('tr')));
      $(id).addEventListener('pointerleave', () => pointAt(null));
    });
  }

  // The page drifts gently while nobody is using it (see .is-idle in the stylesheet).
  function watchForIdle() {
    let idleTimer;
    const wake = () => {
      document.body.classList.remove('is-idle');
      clearTimeout(idleTimer);
      idleTimer = setTimeout(() => document.body.classList.add('is-idle'), 3000);
    };
    ['pointermove', 'pointerdown', 'keydown', 'wheel', 'touchstart', 'focusin'].forEach((type) => {
      window.addEventListener(type, wake, { passive: true });
    });
    wake();
  }

  async function init() {
    await loadData();
    connect();
    applySettings();
    watchForIdle();
  }

  init();
})();
