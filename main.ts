// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// One program answers 10 nonogram puzzles (15x15 to 70x70) in a single run:
//   node /bot/main.ts   reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
// Deterministic: every budget is counted in line solves, never the wall clock,
// so two runs write the same bytes. No network, no environment, no randomness.
//
// Method (LalaFrogKK-style: fast DP line solver + propagation + fully probing +
// backtracking):
//   1. Exact DP line solver: for each row/column, the forward/backward feasibility
//      tables over its block clues tell which cells every placement agrees on.
//   2. Propagation to a fixed point, with dirty-line tracking.
//   3. Fully probing: try each unknown cell both ways; a value that contradicts
//      is ruled out, cells both trials agree on are set.
//   4. Depth-first search over the remaining unknowns, branching on the first
//      unknown cell of the line with the fewest unknowns, probing again at nodes
//      with few unknowns left. Iterative, with an explicit stack.
//   5. A puzzle that runs out of budget is still answered with its partial grid
//      (unknowns written empty), so the entry always passes the format gate.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets, counted in line solves. Tuned on the practice set so the whole
// run stays far inside the 60 s wall on one CPU while the small and medium
// puzzles get enough probing/search to finish.
const BUDGET_SMALL = 120000; // puzzles up to 30 a side
const BUDGET_MEDIUM = 400000; // puzzles 40-50 a side
const BUDGET_LARGE = 40000; // puzzles 60-70 a side (v1: partial; attacked in v2)
const PROBE_SHARE = 0.5; // share of a puzzle's budget the root probe may spend
const PROBE_AT_NODE = 800; // probe inside search only while unknowns are at most this
const PROBE_NODE_BUDGET = 40000; // work a single node probe may spend

// ---------------------------------------------------------------- parsing

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const out = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ------------------------------------------------------------- line solver
//
// Scratch buffers, grown once to the largest line seen and reused across
// calls (solveLine is synchronous and never re-enters itself).
const scratch = {
  emptyBefore: new Int32Array(0),
  filledBefore: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
};

function ensureScratch(L, k) {
  if (scratch.emptyBefore.length < L + 1) {
    scratch.emptyBefore = new Int32Array(L + 1);
    scratch.filledBefore = new Int32Array(L + 1);
    scratch.canEmpty = new Uint8Array(L);
    scratch.fillMark = new Int32Array(L + 1);
  }
  if (scratch.fwd.length < (k + 1) * (L + 1)) scratch.fwd = new Uint8Array((k + 1) * (L + 1));
  if (scratch.bwd.length < (k + 1) * (L + 2)) scratch.bwd = new Uint8Array((k + 1) * (L + 2));
}

// One line solved exactly: `line` against `clue`. Writes the cells every
// placement agrees on into `out` (UNKNOWN where placements disagree) and
// answers true, or false when no placement fits.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = scratch;
  // The DP tables are reused across calls: zero the region this call uses,
  // since the loops below do not write every cell (fwd[j][0], bwd[j][L]).
  fwd.fill(0, 0, (k + 1) * (L + 1));
  bwd.fill(0, 0, (k + 1) * (L + 2));
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }

  // fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0, i).
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j*(L+2)+i]: blocks j..k-1 fit in [i, L).
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // canEmpty[c]: some placement leaves c empty. fillMark: placements covering c.
  canEmpty.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ------------------------------------------------------------ verification

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ------------------------------------------------------------ propagation

// Line solving to a fixed point on `grid` (changed in place). `work` counts
// the line solves spent; stops at `budget` with status 'stuck'.
function propagate(puzzle, grid, budget, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// --------------------------------------------------------------- probing

// Line solving with one cell set, on a copy: the copy and its status.
function trial(puzzle, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = propagate(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Fully probing on `grid` (changed in place): line solving, then each unknown
// cell tried filled and empty; a value that contradicts is ruled out, the
// cells both trials agree on are set, until a full pass moves nothing.
function probe(puzzle, grid, budget) {
  let work = 0;
  const r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ------------------------------------------------------------------ search

// The unknown cell to branch on: the first unknown cell of the line with the
// fewest unknown cells (rows and columns both considered).
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search with an explicit stack. Settles each node by propagation,
// probing again while few unknowns are left. Returns the solved grid, or the
// best grid reached when the budget runs out or the tree is exhausted.
function dfs(puzzle, startGrid, budget) {
  let work = 0;
  let grid = startGrid.slice();
  const stack = []; // {grid (before the branch), cell, stage} stage 0: FILLED tried
  for (;;) {
    let status;
    const unknowns = countUnknown(grid);
    if (unknowns === 0) {
      status = verify(puzzle, grid) ? 'solved' : 'contradiction';
    } else if (unknowns <= PROBE_AT_NODE) {
      const pr = probe(puzzle, grid, Math.min(budget - work, PROBE_NODE_BUDGET));
      work += pr.work;
      status = pr.status;
    } else {
      const r = propagate(puzzle, grid, budget - work);
      work += r.work;
      status = r.status;
    }
    if (work > budget) return { solved: false, grid, work, out: true };
    if (status === 'solved') return { solved: true, grid, work, out: false };
    if (status === 'contradiction') {
      let frame = null;
      while (stack.length > 0) {
        const top = stack.pop();
        if (top.stage === 0) {
          frame = top;
          break;
        }
      }
      if (!frame) return { solved: false, grid, work, out: false };
      grid = frame.grid.slice();
      grid[frame.cell] = EMPTY;
      frame.stage = 1;
      stack.push(frame);
      continue;
    }
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return { solved: false, grid, work, out: false };
    stack.push({ grid: grid.slice(), cell, stage: 0 });
    grid[cell] = FILLED;
  }
}

// -------------------------------------------------------------- per puzzle

function solvePuzzle(puzzle, budget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  let work = 0;
  const first = propagate(puzzle, grid, budget);
  work += first.work;
  if (first.status === 'solved') return { grid, solved: true, work };
  if (first.status !== 'stuck' || work > budget) return { grid, solved: false, work };
  const probeBudget = Math.floor(budget * PROBE_SHARE);
  const pr = probe(puzzle, grid, probeBudget);
  work += pr.work;
  if (pr.status === 'solved') return { grid, solved: true, work };
  if (pr.status !== 'stuck' || work > budget) return { grid, solved: false, work };
  const d = dfs(puzzle, grid, budget - work);
  work += d.work;
  return { grid: d.grid, solved: d.solved, work };
}

function budgetFor(puzzle) {
  const side = Math.max(puzzle.width, puzzle.height);
  if (side <= 30) return BUDGET_SMALL;
  if (side <= 50) return BUDGET_MEDIUM;
  return BUDGET_LARGE;
}

// ------------------------------------------------------------------- main

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle, budgetFor(puzzle));
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
