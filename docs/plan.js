// The transfer plan: what each place should end up with, and which transfers get it there.
// It is worked out directly from the starting grid, with no learning involved.
// Reading and writing CSV uses Papa Parse (loaded before this file).
(function () {
  const MIN_SIDE = 3;
  const MAX_SIDE = 10;

  const rowOf = (index, side) => Math.floor(index / side);
  const columnOf = (index, side) => index % side;

  // "A1" is the top-left square, "B3" the second row, third column.
  function label(index, side) {
    const row = String.fromCharCode(65 + rowOf(index, side));
    return `${row}${columnOf(index, side) + 1}`;
  }

  // Units travel between neighbouring squares, so the distance is counted in steps along the grid.
  function stepsApart(a, b, side) {
    const rows = Math.abs(rowOf(a, side) - rowOf(b, side));
    const columns = Math.abs(columnOf(a, side) - columnOf(b, side));
    return rows + columns;
  }

  // Every place gets the fair share rounded down. The units left over stay with the places
  // that already hold the most, because that means moving the fewest units.
  function targets(grid) {
    const total = grid.reduce((sum, units) => sum + units, 0);
    const base = Math.floor(total / grid.length);
    const leftover = total % grid.length;

    const target = grid.map(() => base);
    const richestFirst = grid.map((_, index) => index).sort((a, b) => grid[b] - grid[a]);
    for (const index of richestFirst.slice(0, leftover)) {
      target[index] += 1;
    }
    return target;
  }

  function closestPair(spare, short, side) {
    let best = null;
    spare.forEach((canGive, from) => {
      if (canGive === 0) return;
      short.forEach((needs, to) => {
        if (needs === 0) return;
        const steps = stepsApart(from, to, side);
        if (best === null || steps < best.steps) {
          best = { from, to, steps };
        }
      });
    });
    return best;
  }

  // Keep pairing the closest place with spare units and the closest place that is short.
  function transfers(grid, target, side) {
    const spare = grid.map((units, index) => Math.max(0, units - target[index]));
    const short = grid.map((units, index) => Math.max(0, target[index] - units));
    const moves = [];

    let pair = closestPair(spare, short, side);
    while (pair !== null) {
      const units = Math.min(spare[pair.from], short[pair.to]);
      spare[pair.from] -= units;
      short[pair.to] -= units;
      moves.push({ from: pair.from, to: pair.to, units, steps: pair.steps });
      pair = closestPair(spare, short, side);
    }
    return moves;
  }

  function makePlan(grid, side) {
    const target = targets(grid);
    const moves = transfers(grid, target, side);
    const unitsMoved = moves.reduce((sum, move) => sum + move.units, 0);
    const unitSteps = moves.reduce((sum, move) => sum + move.units * move.steps, 0);
    return { target, moves, unitsMoved, unitSteps };
  }

  // The side of the square grid a list of places fills, or null if it doesn't fill one.
  function sideFor(count) {
    const side = Math.round(Math.sqrt(count));
    const isSquare = side * side === count;
    return isSquare && side >= MIN_SIDE && side <= MAX_SIDE ? side : null;
  }

  function sizeProblem(count) {
    const fewest = MIN_SIDE * MIN_SIDE;
    const most = MAX_SIDE * MAX_SIDE;
    if (count < fewest) {
      return `${count} places: add ${fewest - count}, the grid needs at least ${fewest}.`;
    }
    if (count > most) {
      return `${count} places: remove ${count - most}, the grid holds at most ${most}.`;
    }
    const smaller = Math.floor(Math.sqrt(count)) ** 2;
    const larger = Math.ceil(Math.sqrt(count)) ** 2;
    return `${count} places don't fill a square grid: add ${larger - count} or remove ${count - smaller}.`;
  }

  // One row per place: name, units. A header row is optional.
  function readPlaces(text) {
    const rows = Papa.parse(text.trim(), { skipEmptyLines: true }).data;
    const places = rows.map((cells) => ({
      name: String(cells[0] ?? '').trim(),
      units: Number(cells[1]),
    }));

    const firstRowIsHeader = places.length > 0 && !Number.isFinite(places[0].units);
    if (firstRowIsHeader) places.shift();

    const badRow = places.findIndex((place) => {
      return !place.name || !Number.isInteger(place.units) || place.units < 0;
    });
    if (badRow >= 0) {
      return { error: `Row ${badRow + 1} needs a name and a whole number of units.` };
    }
    if (sideFor(places.length) === null) {
      return { error: sizeProblem(places.length) };
    }
    return { places };
  }

  function planCsv(plan, side, names) {
    const nameOf = (index) => (names ? names[index] : '');
    return Papa.unparse({
      fields: ['from', 'from_name', 'to', 'to_name', 'units', 'steps_apart'],
      data: plan.moves.map((move) => [
        label(move.from, side), nameOf(move.from),
        label(move.to, side), nameOf(move.to),
        move.units, move.steps,
      ]),
    });
  }

  window.AllocatePlan = { label, makePlan, readPlaces, sideFor, planCsv };
})();
