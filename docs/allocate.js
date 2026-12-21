// Port of allocate/env.py, allocate/baselines.py and allocate/wrappers.py.
// Grids are flat arrays of N*N integers in row-major order; positions are [row, col].
(function () {
  function create(N = 5, TOTAL = 50) {
    const THRESHOLD = 1, MAX_STEPS = 20 * N * N; // 500 for 25 schools, as in training
    const UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3, REDISTRIBUTE = 4;
    const MOVES = [[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]]; // indexed by action

    const onGrid = ([x, y]) => x >= 0 && x < N && y >= 0 && y < N;
    const moved = ([x, y], action) => [x + MOVES[action][0], y + MOVES[action][1]];

    // Up, down, left, right, in that order; splitEvenly relies on the order.
    const neighbours = (pos) => [UP, DOWN, LEFT, RIGHT].map((action) => moved(pos, action)).filter(onGrid);

    function splitEvenly(grid, pos) {
      const schools = [pos, ...neighbours(pos)].map(([x, y]) => x * N + y);
      const out = grid.slice();
      const sum = schools.reduce((s, i) => s + out[i], 0);
      const avg = Math.floor(sum / schools.length), rem = sum % schools.length;
      schools.forEach((i, k) => { out[i] = avg + (k < rem ? 1 : 0); });
      return out;
    }

    const sum = (values) => values.reduce((s, v) => s + v, 0);
    const mean = (grid) => sum(grid) / grid.length;
    const balanced = (grid) => Math.max(...grid) - Math.min(...grid) <= THRESHOLD;

    // Resource units sitting in the wrong school: half the total distance from the fair share.
    const imbalance = (grid) => {
      const fairShare = mean(grid);
      return grid.reduce((s, v) => s + Math.abs(v - fairShare), 0) / 2;
    };

    // The imbalance times the number of schools, in whole numbers, so ties compare exactly.
    function spread(grid) {
      const total = sum(grid);
      return grid.reduce((s, v) => s + Math.abs(v * grid.length - total), 0);
    }

    function gini(grid) {
      const x = grid.slice().sort((a, b) => a - b);
      const n = x.length;
      return x.reduce((s, v, i) => s + (2 * (i + 1) - n - 1) * v, 0) / (n * sum(x));
    }

    class Env {
      constructor(start) { this.reset(start); }
      reset({ grid, agent }) {
        this.state = grid.slice();
        this.agent = agent.slice();
        this.steps = 0;
        this.total = sum(this.state);
        this.done = false;
        this.terminated = false;
        this.ret = 0;
      }
      step(action) {
        this.steps += 1;
        const next = moved(this.agent, action);
        if (onGrid(next)) {
          this.agent = next;
          this.state = splitEvenly(this.state, this.agent);
        }
        this.terminated = balanced(this.state);
        const truncated = !this.terminated && this.steps >= MAX_STEPS;
        const reward = -imbalance(this.state) / this.total;
        this.ret += reward;
        this.done = this.terminated || truncated;
        return reward;
      }
    }

    function stepTowards(pos, target) {
      const dx = target[0] - pos[0], dy = target[1] - pos[1];
      if (Math.abs(dx) >= Math.abs(dy) && dx !== 0) return dx > 0 ? DOWN : UP;
      if (dy !== 0) return dy > 0 ? RIGHT : LEFT;
      return REDISTRIBUTE;
    }

    class EvenSplit {
      constructor() {
        this.path = [];
        for (let r = 0; r < N; r++) {
          for (let k = 0; k < N; k++) {
            const c = r % 2 === 0 ? k : N - 1 - k;
            this.path.push([r, c]);
          }
        }
        this.reset();
      }
      reset() { this.direction = 1; }
      act(grid, pos) {
        const index = this.path.findIndex(([r, c]) => r === pos[0] && c === pos[1]);
        let next = index + this.direction;
        if (next < 0 || next >= this.path.length) {
          this.direction = -this.direction;
          next = index + this.direction;
        }
        return stepTowards(pos, this.path[next]);
      }
    }

    function greedyAction(grid, pos) {
      const before = spread(grid);
      let bestAction = null, bestGain = 0;
      MOVES.forEach((_, action) => {
        const p = moved(pos, action);
        if (!onGrid(p)) return;
        const gain = before - spread(splitEvenly(grid, p));
        if (gain > bestGain) { bestAction = action; bestGain = gain; }
      });
      return bestAction;
    }

    function goalValue(grid, pos) {
      const upperShare = Math.ceil(mean(grid));
      // Units above the fair share rounded up are spare; once no school is above it, a school at it has one too
      const spareAbove = Math.max(...grid) > upperShare ? upperShare : upperShare - 1;
      return grid[pos[0] * N + pos[1]] > spareAbove ? Math.min(...grid) : Math.max(...grid);
    }

    class NeediestFirst {
      constructor() { this.goal = null; }
      reset() { this.goal = null; }
      target(grid, pos, value) {
        let best = null, bestDistance = Infinity;
        grid.forEach((v, i) => {
          if (v !== value) return;
          const c = [Math.floor(i / N), i % N];
          const distance = Math.abs(c[0] - pos[0]) + Math.abs(c[1] - pos[1]);
          // Cells come in row order, so only a strictly nearer one replaces the current best
          if (distance < bestDistance) { best = c; bestDistance = distance; }
        });
        return best;
      }
      act(grid, pos) {
        const action = greedyAction(grid, pos);
        if (action !== null) {
          this.goal = null;
          return action;
        }
        // Nothing helps right now: carry a spare unit to the neediest school, or fetch one. With a
        // fractional fair share, keep the same goal until reached so the agent can't flip back and forth.
        const fair = mean(grid);
        const atGoal = this.goal && this.goal[0] === pos[0] && this.goal[1] === pos[1];
        if (!this.goal || atGoal || Number.isInteger(fair)) this.goal = this.target(grid, pos, goalValue(grid, pos));
        return stepTowards(pos, this.goal);
      }
    }

    class RandomPolicy {
      constructor(rng = Math.random) { this.rng = rng; }
      reset() {}
      act() { return Math.floor(this.rng() * MOVES.length); }
    }

    // Agent-centred (2, 2N-1, 2N-1) window, flattened channel-first like torch's Flatten.
    function agentCentred(grid, pos) {
      const W = 2 * N - 1;
      const obs = new Float64Array(2 * W * W);
      // Resources in fair shares, rounded to float32 as in the Python observation
      const scale = (N * N) / sum(grid);
      const top = N - 1 - pos[0], left = N - 1 - pos[1];
      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) {
          const i = (top + r) * W + left + c;
          obs[i] = Math.fround(grid[r * N + c] * scale);
          obs[W * W + i] = 1;
        }
      }
      return obs;
    }

    const decode = (b64) => new Float32Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer);

    // Deterministic PPO actor: tanh MLP, then the action logits; argmax is model.predict(deterministic=True).
    class PPOPolicy {
      constructor(spec) {
        this.layers = spec.layers.map((l) => ({ rows: l.weight.shape[0], cols: l.weight.shape[1],
          w: decode(l.weight.data), b: decode(l.bias.data) }));
      }
      reset() {}
      logits(grid, pos) {
        let h = agentCentred(grid, pos);
        this.layers.forEach((l, k) => {
          const out = new Float64Array(l.rows);
          for (let r = 0; r < l.rows; r++) {
            let s = l.b[r];
            for (let c = 0; c < l.cols; c++) s += l.w[r * l.cols + c] * h[c];
            out[r] = k < this.layers.length - 1 ? Math.tanh(s) : s;
          }
          h = out;
        });
        return h;
      }
      act(grid, pos) {
        const z = this.logits(grid, pos);
        return z.reduce((best, v, i) => (v > z[best] ? i : best), 0);
      }
    }

    // Seeded generator (mulberry32) for new grids and the random policy.
    function rng(seed) {
      let a = seed >>> 0;
      return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    // Starting rule of env.reset: floor(N/2) schools (two on 5 x 5) get up to TOTAL/4 each, the rest lands on
    // random schools. The random numbers differ from numpy's, so the same seed gives a different grid than Python.
    function randomStart(rand) {
      const int = (n) => Math.floor(rand() * n);
      const grid = new Array(N * N).fill(0);

      const cells = [...Array(N * N).keys()];
      for (let i = cells.length - 1; i > 0; i--) {
        const j = int(i + 1);
        [cells[i], cells[j]] = [cells[j], cells[i]];
      }
      let remaining = TOTAL;
      for (const cell of cells.slice(0, Math.max(1, Math.floor(N / 2)))) {
        if (remaining <= 0) break;
        const cap = Math.max(1, Math.min(remaining, Math.floor(TOTAL / 4)));
        grid[cell] = 1 + int(cap);
        remaining -= grid[cell];
      }
      while (remaining > 0) {
        const allocation = 1 + int(remaining);
        grid[int(N * N)] += allocation;
        remaining -= allocation;
      }
      return { grid, agent: [int(N), int(N)] };
    }

    function rollout(policy, start) {
      const env = new Env(start);
      const actions = [];
      policy.reset();
      while (!env.done) {
        const action = policy.act(env.state, env.agent);
        actions.push(action);
        env.step(action);
      }
      return { steps: env.steps, ret: env.ret, balanced: env.terminated, grid: env.state, agent: env.agent, actions };
    }

    return { N, TOTAL, MAX_STEPS, UP, DOWN, LEFT, RIGHT, REDISTRIBUTE, neighbours, splitEvenly, imbalance, balanced,
      gini, Env, EvenSplit, NeediestFirst, RandomPolicy, PPOPolicy, agentCentred, rng, randomStart, rollout };
  }

  window.Allocate = Object.assign(create(), { create });
})();
