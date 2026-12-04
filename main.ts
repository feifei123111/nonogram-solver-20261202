// Nonogram solver for make.fun nonogram-solver-01-run-20261202 — v5 kernel.
//
// One program answers 10 nonogram puzzles (15x15 to 70x70) in a single run:
//   node /bot/main.ts   reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
// Deterministic: every budget is counted in sweeps and attempts, never the
// wall clock, and every tie is broken by a fixed rule, so two runs of this
// program write the same bytes. No network, no environment, no randomness.
//
// Method (one exact line DP used three ways; no search tree):
//   1. The DP over a line's block clues, in three modes sharing one
//      forward/backward decomposition: Viterbi (the max-weight
//      placement for given per-cell integer weights), feasibility
//      (the cells every placement agrees on, with hard +/-BIG
//      weights), and counting (exact placement marginals).
//   2. Seeding: hard-weight line solving to a fixed point fixes the
//      cells the clues already force (the generator guarantees this
//      alone cannot finish a puzzle, but it shrinks the free grid).
//   3. Phase A — alternating projection: a fixed-point integer
//      weight grid over the free cells; each sweep projects every
//      row, then every column, and the weights of violated lines
//      move toward their projections by an EMA step plus a Flip
//      push. Restarts perturb the counting-marginal initial weights
//      by a pure coordinate hash and anchor on the consensus of
//      earlier attempts. This alone solves the smaller puzzles.
//   4. Phase E — belief propagation: the counting DP, weighted by
//      the cells' current fill probabilities, gives exact line
//      marginals; lines exchange damped log-odds messages (cavity
//      form). Where the hard dynamics settle into one-sided
//      attractors (one axis fully satisfied, the other stuck), BP's
//      soft messages still converge to a near-miss.
//   5. Phase F — decimation: the most confident free cells of the
//      best BP run are fixed to their belief's sign, the
//      consequences propagate, and BP and the projection dynamics
//      rerun on the reduced problem (extra rounds while the miss is
//      small). A polish step then seeds the dynamics from the
//      near-miss grid itself. Mid-size puzzles that survive all
//      this fall back to axis-phase restarts (one axis drives, the
//      other nudges), focused restarts, and a consensus phase.
//   6. The sign grid is checked against every clue after each pass;
//      a fully consistent grid is the answer, and a puzzle that
//      never converges is answered with the best grid seen (fewest
//      violated lines, then fewest violated columns), so the entry
//      always passes the format gate.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Fixed-point constants. Weights are integers; a projected cell is worth
// +/-S. BIG is the hard-constraint weight inside the DP: one hard cell
// outweighs any sum of soft weights on a line (a line has at most 70
// cells, and soft weights are clamped to +/-CAP, so 70*CAP < BIG).
const S = 1024;
const CAP = 32768;
const BIG = 1 << 24;
const NEG = -(1 << 30); // infeasible sentinel in the DP tables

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

// ------------------------------------------------------------ verification

function lineClueOf(cells, n, get) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (get(i) === FILLED) run++;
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

// Number of lines (rows + columns) whose clue the grid violates.
// When badRow/badCol arrays are passed they are filled per line.
function badLines(puzzle, grid, badRow = null, badCol = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  let bad = 0;
  for (let y = 0; y < H; y++) {
    const c = lineClueOf(null, W, (x) => grid[y * W + x]);
    const b = !sameClue(c, rows[y]);
    if (badRow) badRow[y] = b ? 1 : 0;
    if (b) bad++;
  }
  for (let x = 0; x < W; x++) {
    const c = lineClueOf(null, H, (y) => grid[y * W + x]);
    const b = !sameClue(c, cols[x]);
    if (badCol) badCol[x] = b ? 1 : 0;
    if (b) bad++;
  }
  return bad;
}

function verify(puzzle, grid) {
  return badLines(puzzle, grid) === 0;
}

// ------------------------------------------------------- the line DP core
//
// Scratch for one line, grown once to the largest line and reused (the DP
// is synchronous and never re-enters itself).
const sc = {
  L: 0,
  eff: new Int32Array(0), // effective per-cell weights for this line
  ps: new Int32Array(0), // prefix sums of eff
  heB: new Int32Array(0), // prefix counts of hard-empty cells (eff <= -BIG)
  hfB: new Int32Array(0), // prefix counts of hard-filled cells (eff >= BIG)
  F: new Int32Array(0), // forward table, (k+1) x (L+1)
  B: new Int32Array(0), // backward table, (k+1) x (L+2)
  cF: new Float64Array(0), // counting forward table, (k+1) x (L+1)
  cB: new Float64Array(0), // counting backward table, (k+1) x (L+2)
  place: new Uint8Array(0), // projection result: 1 = filled
};

function ensureScratch(L, k) {
  if (sc.eff.length < L) {
    sc.eff = new Int32Array(L);
    sc.ps = new Int32Array(L + 1);
    sc.heB = new Int32Array(L + 1);
    sc.hfB = new Int32Array(L + 1);
    sc.place = new Uint8Array(L);
  }
  if (sc.F.length < (k + 1) * (L + 1)) sc.F = new Int32Array((k + 1) * (L + 1));
  if (sc.B.length < (k + 1) * (L + 2)) sc.B = new Int32Array((k + 1) * (L + 2));
  if (sc.cF.length < (k + 1) * (L + 1)) sc.cF = new Float64Array((k + 1) * (L + 1));
  if (sc.cB.length < (k + 1) * (L + 2)) sc.cB = new Float64Array((k + 1) * (L + 2));
  sc.L = L;
}

// Prefix data for the weights currently in sc.eff[0..L).
function prepLine(L) {
  const { eff, ps, heB, hfB } = sc;
  ps[0] = 0;
  heB[0] = 0;
  hfB[0] = 0;
  for (let i = 0; i < L; i++) {
    const w = eff[i];
    ps[i + 1] = ps[i] + w;
    heB[i + 1] = heB[i] + (w <= -BIG ? 1 : 0);
    hfB[i + 1] = hfB[i] + (w >= BIG ? 1 : 0);
  }
}

// Forward table. F[j*(L+1)+i] = best total weight placing blocks 0..j-1
// entirely inside [0, i). A block ending at i needs its cells free of
// hard-empty cells and the cell before it (when it is not the first
// block) not hard-filled; a cell left empty must not be hard-filled.
// Returns F[k*(L+1)+L], the best weight of any full placement (NEG when
// no placement fits).
function computeF(clue) {
  const L = sc.L;
  const k = clue.length;
  const W1 = L + 1;
  const { F, ps, heB, hfB } = sc;
  F[0] = 0;
  for (let i = 1; i <= L; i++) {
    F[i] = hfB[i] - hfB[i - 1] === 0 && F[i - 1] > NEG / 2 ? F[i - 1] : NEG;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    F[base] = NEG;
    for (let i = 1; i <= L; i++) {
      let best = NEG;
      if (hfB[i] - hfB[i - 1] === 0 && F[base + i - 1] > NEG / 2) best = F[base + i - 1];
      const s = i - len;
      if (s >= 0 && heB[i] - heB[s] === 0) {
        let left = NEG;
        if (j === 1) left = F[s];
        else if (s >= 1 && hfB[s] - hfB[s - 1] === 0) left = F[prev + s - 1];
        if (left > NEG / 2) {
          const v = left + (ps[i] - ps[s]);
          if (v > best) best = v;
        }
      }
      F[base + i] = best;
    }
  }
  return F[k * W1 + L];
}

// Backward table. B[j*(L+2)+i] = best total weight placing blocks
// j..k-1 entirely inside [i, L). Mirrors computeF from the right.
function computeB(clue) {
  const L = sc.L;
  const k = clue.length;
  const W2 = L + 2;
  const { B, ps, heB, hfB } = sc;
  const kb = k * W2;
  for (let i = 0; i <= L; i++) {
    B[kb + i] = hfB[L] - hfB[i] === 0 ? 0 : NEG;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    B[base + L] = NEG;
    for (let i = L - 1; i >= 0; i--) {
      let best = NEG;
      if (hfB[i + 1] - hfB[i] === 0 && B[base + i + 1] > NEG / 2) best = B[base + i + 1];
      const e = i + len;
      if (e <= L && heB[e] - heB[i] === 0) {
        let right = NEG;
        if (j === k - 1) right = B[kb + e];
        else if (e < L && hfB[e + 1] - hfB[e] === 0) right = B[next + e + 1];
        if (right > NEG / 2) {
          const v = right + (ps[e] - ps[i]);
          if (v > best) best = v;
        }
      }
      B[base + i] = best;
    }
  }
}

// Viterbi backtrack over the forward table: writes one max-weight
// placement into sc.place (1 = filled). Call only when computeF found
// the line feasible. Ties are broken toward placing a block, always the
// same way, so the projection is a pure function of the weights.
function backtrack(clue) {
  const L = sc.L;
  const W1 = L + 1;
  const { F, ps, heB, hfB, place } = sc;
  place.fill(0, 0, L);
  let j = clue.length;
  let i = L;
  while (j > 0 && i > 0) {
    const len = clue[j - 1];
    const s = i - len;
    let blockVal = NEG;
    if (s >= 0 && heB[i] - heB[s] === 0) {
      let left = NEG;
      if (j === 1) left = F[s];
      else if (s >= 1 && hfB[s] - hfB[s - 1] === 0) left = F[(j - 1) * W1 + s - 1];
      if (left > NEG / 2) blockVal = left + (ps[i] - ps[s]);
    }
    if (blockVal > NEG / 2 && blockVal === F[j * W1 + i]) {
      for (let c = s; c < i; c++) place[c] = 1;
      i = j === 1 ? s : s - 1;
      j--;
    } else {
      i--;
    }
  }
}

// With F and B computed for hard weights: can cell c be left empty in
// some placement? Can it be filled in some placement?
function canEmpty(clue, c) {
  const L = sc.L;
  const W1 = L + 1;
  const W2 = L + 2;
  const { F, B } = sc;
  for (let j = 0; j <= clue.length; j++) {
    if (F[j * W1 + c] > NEG / 2 && B[j * W2 + c + 1] > NEG / 2) return true;
  }
  return false;
}

function canFill(clue, c) {
  const L = sc.L;
  const W1 = L + 1;
  const W2 = L + 2;
  const { F, B, ps, heB, hfB } = sc;
  const k = clue.length;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const sMin = Math.max(0, c - len + 1);
    const sMax = Math.min(c, L - len);
    for (let s = sMin; s <= sMax; s++) {
      const e = s + len;
      if (heB[e] - heB[s] !== 0) continue;
      let left = NEG;
      if (j === 0) left = F[s];
      else if (s >= 1 && hfB[s] - hfB[s - 1] === 0) left = F[j * W1 + s - 1];
      if (left <= NEG / 2) continue;
      let right = NEG;
      if (j === k - 1) right = B[k * W2 + e];
      else if (e < L && hfB[e + 1] - hfB[e] === 0) right = B[(j + 1) * W2 + e + 1];
      if (right > NEG / 2) return true;
    }
  }
  return false;
}

// ------------------------------------------------- counting DP (marginals)
//
// The same forward/backward decomposition in the counting semiring:
// cF[j*(L+1)+i] = number of ways to place blocks 0..j-1 inside [0, i)
// (respecting the hard cells encoded in sc.eff), cB mirrored. From the
// two tables, the number of placements of the line that cover a cell
// and that leave it empty give the cell's exact fill share under a
// uniform distribution over the line's placements.
function countF(clue) {
  const L = sc.L;
  const k = clue.length;
  const W1 = L + 1;
  const { cF, heB, hfB } = sc;
  cF[0] = 1;
  for (let i = 1; i <= L; i++) {
    cF[i] = hfB[i] - hfB[i - 1] === 0 ? cF[i - 1] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    cF[base] = 0;
    for (let i = 1; i <= L; i++) {
      let total = hfB[i] - hfB[i - 1] === 0 ? cF[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && heB[i] - heB[s] === 0) {
        if (j === 1) total += cF[s];
        else if (s >= 1 && hfB[s] - hfB[s - 1] === 0) total += cF[prev + s - 1];
      }
      cF[base + i] = total;
    }
  }
  return cF[k * W1 + L];
}

function countB(clue) {
  const L = sc.L;
  const k = clue.length;
  const W2 = L + 2;
  const { cB, hfB } = sc;
  const kb = k * W2;
  for (let i = 0; i <= L; i++) {
    cB[kb + i] = hfB[L] - hfB[i] === 0 ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    cB[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let total = hfB[i + 1] - hfB[i] === 0 ? cB[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && sc.heB[e] - sc.heB[i] === 0) {
        if (j === k - 1) total += cB[kb + e];
        else if (e < L && hfB[e + 1] - hfB[e] === 0) total += cB[next + e + 1];
      }
      cB[base + i] = total;
    }
  }
}

// Placements of the line (counting tables computed) that fill cell c,
// and that leave cell c empty.
function coverCount(clue, c) {
  const L = sc.L;
  const W1 = L + 1;
  const W2 = L + 2;
  const { cF, cB, heB, hfB } = sc;
  const k = clue.length;
  let total = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const sMin = Math.max(0, c - len + 1);
    const sMax = Math.min(c, L - len);
    for (let s = sMin; s <= sMax; s++) {
      const e = s + len;
      if (heB[e] - heB[s] !== 0) continue;
      let left = 0;
      if (j === 0) left = cF[s];
      else if (s >= 1 && hfB[s] - hfB[s - 1] === 0) left = cF[j * W1 + s - 1];
      if (left === 0) continue;
      let right = 0;
      if (j === k - 1) right = cB[k * W2 + e];
      else if (e < L && hfB[e + 1] - hfB[e] === 0) right = cB[(j + 1) * W2 + e + 1];
      total += left * right;
    }
  }
  return total;
}

function emptyCount(clue, c) {
  const W1 = sc.L + 1;
  const W2 = sc.L + 2;
  const { cF, cB } = sc;
  let total = 0;
  for (let j = 0; j <= clue.length; j++) {
    total += cF[j * W1 + c] * cB[j * W2 + c + 1];
  }
  return total;
}

// Warm-start weights from exact per-line placement marginals: each
// free cell starts with the sum over its row and column of a
// log-odds-style score of the share of the line's placements that
// fill it. This is the combinatorial evidence of both clues, before
// any dynamics run.
function marginalInit(puzzle, state) {
  const { width: W, height: H, rows, cols } = puzzle;
  const init = new Int32Array(W * H);
  const addLine = (clue, L, getState, add) => {
    ensureScratch(L, clue.length);
    for (let i = 0; i < L; i++) {
      const v = getState(i);
      sc.eff[i] = v === FILLED ? BIG : v === EMPTY ? -BIG : 0;
    }
    prepLine(L);
    const total = countF(clue);
    countB(clue);
    if (total <= 0) return;
    for (let c = 0; c < L; c++) {
      if (getState(c) !== UNKNOWN) continue;
      const fill = coverCount(clue, c);
      const empty = emptyCount(clue, c);
      if (fill + empty <= 0) continue;
      const p = fill / (fill + empty);
      const lo = Math.log((p + 1e-9) / (1 - p + 1e-9));
      add(c, Math.max(-2048, Math.min(2048, Math.round(lo * 256))));
    }
  };
  for (let y = 0; y < H; y++) {
    addLine(rows[y], W, (x) => state[y * W + x], (x, v) => { init[y * W + x] += v; });
  }
  for (let x = 0; x < W; x++) {
    addLine(cols[x], H, (y) => state[y * W + x], (y, v) => { init[y * W + x] += v; });
  }
  return init;
}

// ---------------------------------------------------------------- seeding
//
// Hard-weight line solving to a fixed point: cells that no placement of
// their row or column can fill (or leave empty) are fixed. Starts from
// the hard cells already in `state` (which it extends in place).
// Returns the state grid (UNKNOWN/FILLED/EMPTY), or null when the hard
// cells already contradict a clue.
function propagate(puzzle, state) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      ensureScratch(W, rows[y].length);
      for (let x = 0; x < W; x++) {
        const v = state[y * W + x];
        sc.eff[x] = v === FILLED ? BIG : v === EMPTY ? -BIG : 0;
      }
      prepLine(W);
      if (computeF(rows[y]) <= NEG / 2) return null;
      computeB(rows[y]);
      for (let x = 0; x < W; x++) {
        if (state[y * W + x] !== UNKNOWN) continue;
        const cf = canFill(rows[y], x);
        const ce = canEmpty(rows[y], x);
        if (!cf && !ce) return null;
        if (!cf || !ce) {
          state[y * W + x] = cf ? FILLED : EMPTY;
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      ensureScratch(H, cols[x].length);
      for (let y = 0; y < H; y++) {
        const v = state[y * W + x];
        sc.eff[y] = v === FILLED ? BIG : v === EMPTY ? -BIG : 0;
      }
      prepLine(H);
      if (computeF(cols[x]) <= NEG / 2) return null;
      computeB(cols[x]);
      for (let y = 0; y < H; y++) {
        if (state[y * W + x] !== UNKNOWN) continue;
        const cf = canFill(cols[x], y);
        const ce = canEmpty(cols[x], y);
        if (!cf && !ce) return null;
        if (!cf || !ce) {
          state[y * W + x] = cf ? FILLED : EMPTY;
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  return state;
}

function seed(puzzle) {
  return propagate(puzzle, new Int8Array(puzzle.width * puzzle.height));
}

// ------------------------------------- soft sweeps (exact-marginal BP)
//
// The Viterbi projection is a hard assignment: it snaps each line to
// one placement, and the dynamics around it settle into one-sided
// attractors. The counting tables support a softer update: weight
// every placement of a line by the product of its cells' current
// fill probabilities and take each cell's exact marginal under that
// distribution. Run as loopy belief propagation — each line sends
// every free cell a log-odds message computed from the cavity
// distribution (the cell's belief without that line's own message),
// damped toward the new message each sweep. All arithmetic is
// float64 in a fixed order, so runs are byte-identical.
//
// Scratch: sw.p = per-cell fill probabilities of the current line,
// sw.bp = block products blockProd[j*(L+1)+s] = prod of p over
// [s, s+len_j). The weighted tables reuse sc.cF / sc.cB.
const sw = {
  p: new Float64Array(0),
  bp: new Float64Array(0),
};

function ensureSoft(L, k) {
  if (sw.p.length < L) sw.p = new Float64Array(L);
  if (sw.bp.length < k * (L + 1)) sw.bp = new Float64Array(k * (L + 1));
}

// Weighted forward/backward tables for the line in sw.p.
// Returns the total placement weight (== cF[k*(L+1)+L]).
function softTables(clue) {
  const L = sc.L;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const { cF, cB, bp } = { cF: sc.cF, cB: sc.cB, bp: sw.bp };
  const p = sw.p;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * W1;
    for (let s = 0; s + len <= L; s++) {
      let prod = 1;
      for (let t = s; t < s + len; t++) prod *= p[t];
      bp[base + s] = prod;
    }
  }
  cF[0] = 1;
  for (let i = 1; i <= L; i++) cF[i] = cF[i - 1] * (1 - p[i - 1]);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    const bpBase = (j - 1) * W1;
    cF[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = cF[base + i - 1] * (1 - p[i - 1]);
      const s = i - len;
      if (s >= 0) {
        let left = 0;
        if (j === 1) left = cF[s];
        else if (s >= 1) left = cF[prev + s - 1] * (1 - p[s - 1]);
        v += left * bp[bpBase + s];
      }
      cF[base + i] = v;
    }
  }
  const kb = k * W2;
  // cB[k][i] = product of (1-p) over [i, L)
  cB[kb + L] = 1;
  for (let i = L - 1; i >= 0; i--) cB[kb + i] = cB[kb + i + 1] * (1 - p[i]);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    const bpBase = j * W1;
    cB[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = cB[base + i + 1] * (1 - p[i]);
      const e = i + len;
      if (e <= L) {
        let right = 0;
        if (j === k - 1) right = cB[kb + e];
        else if (e < L) right = cB[next + e + 1] * (1 - p[e]);
        v += bp[bpBase + i] * right;
      }
      cB[base + i] = v;
    }
  }
  return cF[k * W1 + L];
}

// Exact marginal fill probability of every cell of the line under
// the placement distribution in sw.p (tables from softTables).
// Writes into out[0..L).
function softMarginals(clue, out) {
  const L = sc.L;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const { cF, cB, bp } = { cF: sc.cF, cB: sc.cB, bp: sw.bp };
  const p = sw.p;
  const total = cF[k * W1 + L];
  out.fill(0, 0, L);
  if (total <= 0) return;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const bpBase = j * W1;
    for (let s = 0; s + len <= L; s++) {
      let left = 0;
      if (j === 0) left = cF[s];
      else if (s >= 1) left = cF[j * W1 + s - 1] * (1 - p[s - 1]);
      if (left === 0) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = cB[k * W2 + e];
      else if (e < L) right = cB[(j + 1) * W2 + e + 1] * (1 - p[e]);
      const term = left * bp[bpBase + s] * right;
      if (term === 0) continue;
      for (let c = s; c < e; c++) out[c] += term;
    }
  }
  for (let c = 0; c < L; c++) {
    let empty = 0;
    for (let j = 0; j <= k; j++) {
      empty += cF[j * W1 + c] * cB[j * W2 + c + 1];
    }
    empty *= 1 - p[c];
    const cover = out[c];
    const denom = cover + empty;
    out[c] = denom > 0 ? cover / denom : 0.5;
  }
}

// One BP attempt: damped loopy belief propagation over the line
// factors. msgR/msgC hold each line's log-odds message to each cell;
// a cell's belief is the sum of its two messages (prior 0), its sign
// the current grid. A line's new message to a cell is the exact
// marginal log-odds under the cavity distribution (the belief with
// that line's own message removed) minus the cavity log-odds, moved
// toward by cfg.alpha each sweep and clamped to +/-30. Hard cells
// keep probability 0/1 in every line computation and never receive
// messages. Returns the same shape as attempt().
function softAttempt(puzzle, state, cfg) {
  const { width: W, height: H, rows, cols } = puzzle;
  const msgR = new Float64Array(W * H);
  const msgC = new Float64Array(W * H);
  const q = new Float64Array(Math.max(W, H));
  const grid = new Int8Array(W * H);
  const badRow = new Uint8Array(H).fill(1);
  const badCol = new Uint8Array(W).fill(1);
  let best = null;
  let bestBad = Infinity;
  let bestBadC = Infinity;
  const sigmoid = (u) => (u >= 0 ? 1 / (1 + Math.exp(-u)) : Math.exp(u) / (1 + Math.exp(u)));
  const evaluate = () => {
    for (let i = 0; i < W * H; i++) {
      grid[i] = state[i] !== UNKNOWN ? state[i] : msgR[i] + msgC[i] > 0 ? FILLED : EMPTY;
    }
    const bad = badLines(puzzle, grid, badRow, badCol);
    let bc = 0;
    for (let x = 0; x < W; x++) bc += badCol[x];
    if (bad < bestBad || (bad === bestBad && bc < bestBadC)) {
      bestBad = bad;
      bestBadC = bc;
      best = Int8Array.from(grid);
    }
    return bad;
  };
  const rowPass = () => {
    for (let y = 0; y < H; y++) {
      const clue = rows[y];
      ensureScratch(W, clue.length);
      ensureSoft(W, clue.length);
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const st = state[base + x];
        sw.p[x] = st === FILLED ? 1 : st === EMPTY ? 0 : sigmoid(msgC[base + x]);
      }
      if (softTables(clue) <= 0) continue;
      softMarginals(clue, q);
      for (let x = 0; x < W; x++) {
        const i = base + x;
        if (state[i] !== UNKNOWN) continue;
        const qq = Math.min(1 - 1e-9, Math.max(1e-9, q[x]));
        const target = Math.log(qq / (1 - qq)) - msgC[i];
        const nm = msgR[i] + cfg.alpha * (target - msgR[i]);
        msgR[i] = nm > 30 ? 30 : nm < -30 ? -30 : nm;
      }
    }
  };
  const colPass = () => {
    for (let x = 0; x < W; x++) {
      const clue = cols[x];
      ensureScratch(H, clue.length);
      ensureSoft(H, clue.length);
      for (let y = 0; y < H; y++) {
        const st = state[y * W + x];
        sw.p[y] = st === FILLED ? 1 : st === EMPTY ? 0 : sigmoid(msgR[y * W + x]);
      }
      if (softTables(clue) <= 0) continue;
      softMarginals(clue, q);
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (state[i] !== UNKNOWN) continue;
        const qq = Math.min(1 - 1e-9, Math.max(1e-9, q[y]));
        const target = Math.log(qq / (1 - qq)) - msgR[i];
        const nm = msgC[i] + cfg.alpha * (target - msgC[i]);
        msgC[i] = nm > 30 ? 30 : nm < -30 ? -30 : nm;
      }
    }
  };
  const belief = () => {
    const b = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) b[i] = msgR[i] + msgC[i];
    return b;
  };
  for (let sweep = 0; sweep < cfg.sweeps; sweep++) {
    if (cfg.colFirst) {
      colPass();
      if (evaluate() === 0) return { solved: true, grid, belief: belief() };
      rowPass();
    } else {
      rowPass();
      if (evaluate() === 0) return { solved: true, grid, belief: belief() };
      colPass();
    }
    if (evaluate() === 0) return { solved: true, grid, belief: belief() };
  }
  return {
    solved: false,
    grid: best ?? grid,
    bad: bestBad,
    badCols: bestBadC,
    bestByCols: best ?? grid,
    bestByColsBad: bestBad,
    bestByColsBadC: bestBadC,
    belief: belief(),
  };
}

// ------------------------------------------------------- projection sweeps

// One cell's EMA + Flip update toward a projected value p (+S or -S).
function upd(w, p, alphaNum, flip) {
  let nw = w + (((p - w) * alphaNum) >> 8);
  if (w === 0 || (p > 0) !== (w > 0)) nw += p > 0 ? flip : -flip;
  return nw > CAP ? CAP : nw < -CAP ? -CAP : nw;
}

// Deterministic perturbation for restart initial weights: a pure hash
// of the coordinates and the attempt index, in [-768, 767].
function hashPerturb(x, y, a) {
  let h = (Math.imul(x + 1, 374761393) + Math.imul(y + 1, 668265263) + Math.imul(a + 1, 974634211)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (((h ^ (h >>> 16)) % 1536) + 1536) % 1536 - 768;
}

// One attempt: sweep row/column projections over the weight grid until
// the sign grid satisfies every clue or the sweep budget runs out.
// `state` holds the seeded hard cells; weights of hard cells are never
// updated and their effective weight in the DP is +/-BIG.
// cfg: {aR, aC, fR, fC, aMax, sweeps, colFirst} — per-axis EMA starts
// (aR/aC, of 256) ramp toward aMax over the attempt; per-axis Flip
// pushes fR/fC. Equal axes reproduce the round-1 dynamics; unequal
// axes let one direction drive while the other only nudges, which is
// what the axis-phase restarts use to escape the one-sided attractor
// (rows consistent, columns stuck) the plain dynamics settle into.
// The attempt tracks two best grids: best by (violated lines, then
// violated columns) and best by (violated columns, then violated
// lines); both are returned for keep-best selection and reseeding.
function attempt(puzzle, state, initW, cfg) {
  const { width: W, height: H, rows, cols } = puzzle;
  const { sweeps, colFirst } = cfg;
  const aMax = cfg.aMax ?? 255;
  const w = Int32Array.from(initW);
  const grid = new Int8Array(W * H);
  const badRow = new Uint8Array(H).fill(1);
  const badCol = new Uint8Array(W).fill(1);
  let best = null;
  let bestBad = Infinity;
  let bestBadC = Infinity;
  let bestC = null;
  let bestCBad = Infinity;
  let bestCBadC = Infinity;
  let curAR = cfg.aR;
  let curAC = cfg.aC;
  const evaluate = () => {
    for (let i = 0; i < W * H; i++) {
      grid[i] = state[i] !== UNKNOWN ? state[i] : w[i] > 0 ? FILLED : EMPTY;
    }
    const bad = badLines(puzzle, grid, badRow, badCol);
    let bc = 0;
    for (let x = 0; x < W; x++) bc += badCol[x];
    if (bad < bestBad || (bad === bestBad && bc < bestBadC)) {
      bestBad = bad;
      bestBadC = bc;
      best = Int8Array.from(grid);
    }
    if (bc < bestCBadC || (bc === bestCBadC && bad < bestCBad)) {
      bestCBad = bad;
      bestCBadC = bc;
      bestC = Int8Array.from(grid);
    }
    return bad;
  };
  // Project every row, updating weights as we go. Updates are
  // focused: only lines the current sign grid violates move their
  // weights (EMA + Flip). A satisfied line is left exactly as it is —
  // its max-weight placement is usually a different valid placement
  // than the sign grid's line, and pulling weights toward it would
  // destabilise a line that is already right; unfocused updates also
  // cancel out between the two directions and freeze the dynamics.
  const rowPass = () => {
    for (let y = 0; y < H; y++) {
      ensureScratch(W, rows[y].length);
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const st = state[base + x];
        sc.eff[x] = st === FILLED ? BIG : st === EMPTY ? -BIG : w[base + x];
      }
      prepLine(W);
      if (computeF(rows[y]) <= NEG / 2) continue; // cannot happen: seeds are forced
      backtrack(rows[y]);
      if (badRow[y] !== 1) continue; // satisfied line: leave its weights alone
      for (let x = 0; x < W; x++) {
        if (state[base + x] === UNKNOWN) {
          w[base + x] = upd(w[base + x], sc.place[x] === 1 ? S : -S, curAR, cfg.fR * 4);
        }
      }
    }
  };
  // Project every column the same way.
  const colPass = () => {
    for (let x = 0; x < W; x++) {
      ensureScratch(H, cols[x].length);
      for (let y = 0; y < H; y++) {
        const st = state[y * W + x];
        sc.eff[y] = st === FILLED ? BIG : st === EMPTY ? -BIG : w[y * W + x];
      }
      prepLine(H);
      if (computeF(cols[x]) <= NEG / 2) continue;
      backtrack(cols[x]);
      if (badCol[x] !== 1) continue; // satisfied line: leave its weights alone
      for (let y = 0; y < H; y++) {
        if (state[y * W + x] === UNKNOWN) {
          w[y * W + x] = upd(w[y * W + x], sc.place[y] === 1 ? S : -S, curAC, cfg.fC * 4);
        }
      }
    }
  };
  for (let sweep = 0; sweep < sweeps; sweep++) {
    // The EMA steps ramp from their configured starts toward aMax
    // over the attempt: early sweeps average many projections into
    // a compromise, late sweeps crystallise. aMax below 255 keeps
    // seeded anchors from being fully overwritten in one update.
    const t = Math.max(1, sweeps - 1);
    curAR = cfg.aR + Math.floor(((aMax - cfg.aR) * sweep) / t);
    curAC = cfg.aC + Math.floor(((aMax - cfg.aC) * sweep) / t);
    if (colFirst) {
      colPass();
      if (evaluate() === 0) return { solved: true, grid };
      rowPass();
    } else {
      rowPass();
      if (evaluate() === 0) return { solved: true, grid };
      colPass();
    }
    if (evaluate() === 0) return { solved: true, grid };
  }
  return {
    solved: false,
    grid: best ?? grid,
    bad: bestBad,
    badCols: bestBadC,
    bestByCols: bestC ?? best ?? grid,
    bestByColsBad: bestCBad,
    bestByColsBadC: bestCBadC,
  };
}

// -------------------------------------------------------------- per puzzle

// Phase A attempt schedule by size class (round-1 dynamics, trimmed:
// the budget saved here funds the axis phases below). Equal-axis
// configs {a, f, s}: EMA start a (of 256) ramping to 255, Flip f.
function attemptsFor(puzzle) {
  const side = Math.max(puzzle.width, puzzle.height);
  if (side <= 30) {
    return [
      { a: 96, f: 384, s: 400 },
      { a: 128, f: 640, s: 400 },
      { a: 80, f: 896, s: 500 },
      { a: 160, f: 512, s: 500 },
      { a: 64, f: 1024, s: 600 },
      { a: 128, f: 896, s: 600 },
    ];
  }
  if (side <= 50) {
    return [
      { a: 96, f: 384, s: 300 },
      { a: 128, f: 640, s: 300 },
      { a: 80, f: 896, s: 400 },
      { a: 160, f: 512, s: 400 },
      { a: 64, f: 1024, s: 500 },
    ];
  }
  return [
    { a: 96, f: 384, s: 280 },
    { a: 128, f: 640, s: 280 },
  ];
}

// Axis-phase configs: one axis drives (strong EMA + Flip), the other
// only nudges, and the ramp stops at aMax so the seeded grid's anchor
// is not erased in a single update. `drive` says which axis leads;
// the driven axis also passes first.
function driveCfg(drive, sweeps) {
  if (drive === 'C') {
    return { aR: 48, aC: 192, fR: 256, fC: 1280, aMax: 224, sweeps, colFirst: true };
  }
  return { aR: 192, aC: 48, fR: 1280, fC: 256, aMax: 224, sweeps, colFirst: false };
}

// Initial weights seeded from an existing grid: every free cell is
// anchored to the grid's sign, blended with a quarter of the marginal
// evidence, plus a hashed perturbation that is much stronger on cells
// of lines the grid violates (focusAmp) than elsewhere (pertAmp) —
// the settled lines keep their shape, the broken ones get shaken.
function seedFromGrid(puzzle, state, grid, margInit, anchor, pertAmp, focusAmp, a) {
  const { width: W, height: H } = puzzle;
  const badRow = new Uint8Array(H);
  const badCol = new Uint8Array(W);
  badLines(puzzle, grid, badRow, badCol);
  const initW = new Int32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (state[i] !== UNKNOWN) continue;
      let v = (grid[i] === FILLED ? anchor : -anchor) + (margInit[i] >> 2);
      v += hashPerturb(x, y, a) * (badRow[y] === 1 || badCol[x] === 1 ? focusAmp : pertAmp);
      initW[i] = v > CAP - 1024 ? CAP - 1024 : v < -(CAP - 1024) ? -(CAP - 1024) : v;
    }
  }
  return initW;
}

function solvePuzzle(puzzle) {
  const { width: W, height: H } = puzzle;
  let state = seed(puzzle);
  if (state === null) state = new Int8Array(W * H); // defensive; cannot happen
  let unknowns = 0;
  for (let i = 0; i < W * H; i++) if (state[i] === UNKNOWN) unknowns++;
  if (unknowns === 0) {
    return verify(puzzle, state) ? state : state;
  }
  const side = Math.max(W, H);
  const margInit = marginalInit(puzzle, state);
  let best = null;
  let bestBad = Infinity;
  let bestBadC = Infinity;
  let bestC = null; // fewest violated columns seen anywhere
  let bestCBad = Infinity;
  let bestCBadC = Infinity;
  const pool = []; // best grids of every attempt, for the consensus phase
  const consider = (grid) => {
    const br = new Uint8Array(H);
    const bc = new Uint8Array(W);
    const bad = badLines(puzzle, grid, br, bc);
    let nbc = 0;
    for (let x = 0; x < W; x++) nbc += bc[x];
    if (bad < bestBad || (bad === bestBad && nbc < bestBadC)) {
      bestBad = bad;
      bestBadC = nbc;
      best = grid;
    }
    if (nbc < bestCBadC || (nbc === bestCBadC && bad < bestCBad)) {
      bestCBad = bad;
      bestCBadC = nbc;
      bestC = grid;
    }
    pool.push(grid);
    return bad;
  };

  // Phase A: marginal-init attempts (round-1 schedule, with the
  // consensus-vote anchoring between attempts).
  const cfgs = attemptsFor(puzzle);
  const votes = new Int16Array(W * H);
  for (let a = 0; a < cfgs.length; a++) {
    const initW = Int32Array.from(margInit);
    if (a > 0) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (state[i] !== UNKNOWN) continue;
          if (a >= 2 && Math.abs(votes[i]) === a) {
            initW[i] = votes[i] > 0 ? CAP / 2 : -CAP / 2;
          } else {
            initW[i] += hashPerturb(x, y, a) * 4;
          }
        }
      }
    }
    const c = cfgs[a];
    const r = attempt(puzzle, state, initW, {
      aR: c.a, aC: c.a, fR: c.f, fC: c.f, aMax: 255, sweeps: c.s, colFirst: a % 2 === 1,
    });
    if (r.solved) return r.grid;
    consider(r.grid);
    consider(r.bestByCols);
    for (let i = 0; i < W * H; i++) {
      if (state[i] === UNKNOWN) votes[i] += r.grid[i] === FILLED ? 1 : -1;
    }
  }
  if (side <= 30) return best;

  // Phase E: exact-marginal belief propagation. The hard Viterbi
  // dynamics settle into one-sided attractors on the larger puzzles;
  // BP's soft messages are a different route to the same fixed
  // point, and on planted random grids they often converge outright.
  {
    const softCfgs = side <= 50
      ? [
          { sweeps: 500, alpha: 0.5, colFirst: false },
          { sweeps: 500, alpha: 0.35, colFirst: true },
        ]
      : [{ sweeps: 350, alpha: 0.5, colFirst: false }];
    let bpBest = null;
    for (const cfgS of softCfgs) {
      const r = softAttempt(puzzle, state, cfgS);
      if (r.solved) return r.grid;
      consider(r.grid);
      if (bpBest === null || r.bad < bpBest.bad) bpBest = r;
    }

    // Phase F: decimation on the best BP run. Fix the most
    // confident free cells (largest |belief|) to the belief's sign,
    // propagate the consequences, and re-run BP and the Viterbi
    // dynamics on the reduced problem; repeat with the survivors.
    // A fixing round whose cells contradict a clue is abandoned
    // (the fraction shrinks once, then the phase ends). Decimation
    // is what turns BP's near-miss (a handful of violated lines)
    // into a finish: the contested remainder is small enough for
    // either dynamics to close.
    let curState = state;
    let cur = bpBest;
    const fRounds = side <= 50 ? 3 : 4;
    // A near-miss after the scheduled rounds earns two extra
    // decimation rounds: each one shrinks the contested set further.
    const maxRounds = () => fRounds + (bestBad <= 4 ? 2 : 0);
    for (let round = 0; round < maxRounds() && cur !== null; round++) {
      const free = [];
      for (let i = 0; i < W * H; i++) if (curState[i] === UNKNOWN) free.push(i);
      if (free.length === 0) break;
      free.sort((a, b) => Math.abs(cur.belief[b]) - Math.abs(cur.belief[a]) || a - b);
      let prop = null;
      for (const frac of [0.5, 0.25]) {
        const st = Int8Array.from(curState);
        const nFix = Math.floor(free.length * frac);
        for (let k = 0; k < nFix; k++) {
          const i = free[k];
          st[i] = cur.belief[i] > 0 ? FILLED : EMPTY;
        }
        prop = propagate(puzzle, st);
        if (prop !== null) break;
      }
      if (prop === null) break;
      let unknowns = 0;
      for (let i = 0; i < W * H; i++) if (prop[i] === UNKNOWN) unknowns++;
      if (unknowns === 0) {
        if (verify(puzzle, prop)) return prop;
        break;
      }
      curState = prop;
      const r = softAttempt(puzzle, curState, { sweeps: 200, alpha: 0.5, colFirst: round % 2 === 1 });
      if (r.solved) return r.grid;
      consider(r.grid);
      cur = r;
      const initW = marginalInit(puzzle, curState);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (curState[i] === UNKNOWN) initW[i] += hashPerturb(x, y, 200 + round) * 4;
        }
      }
      const rv = attempt(puzzle, curState, initW, {
        aR: 112, aC: 112, fR: 768, fC: 768, aMax: 255, sweeps: 200, colFirst: round % 2 === 0,
      });
      if (rv.solved) return rv.grid;
      consider(rv.grid);
      consider(rv.bestByCols);
    }

    // Polish: when BP + decimation ends within a few lines of a
    // solution, seed the Viterbi dynamics from that near-miss grid
    // (a far better seed than any attractor grid) with varied
    // anchors and drive axes.
    if (bestBad <= 8) {
      const polCfgs = [
        { cfg: driveCfg('R', 250), anchor: 6144, focus: 8 },
        { cfg: driveCfg('C', 250), anchor: 4096, focus: 8 },
        { cfg: { aR: 128, aC: 128, fR: 1024, fC: 1024, aMax: 255, sweeps: 300, colFirst: true }, anchor: 8192, focus: 8 },
      ];
      // Within a few lines of a solution, add looser anchors and a
      // stronger Flip: the last wrong lines need coordinated cell
      // flips that a tight anchor forbids.
      if (bestBad <= 3) {
        polCfgs.push(
          { cfg: { aR: 96, aC: 96, fR: 1600, fC: 1600, aMax: 255, sweeps: 350, colFirst: false }, anchor: 3072, focus: 12 },
          { cfg: driveCfg('R', 300), anchor: 2048, focus: 12 },
          { cfg: driveCfg('C', 300), anchor: 12288, focus: 4 },
        );
      }
      for (let k = 0; k < polCfgs.length; k++) {
        const initW = seedFromGrid(puzzle, state, best, margInit, polCfgs[k].anchor, 2, polCfgs[k].focus, 300 + k);
        const r = attempt(puzzle, state, initW, polCfgs[k].cfg);
        if (r.solved) return r.grid;
        consider(r.grid);
        consider(r.bestByCols);
      }
    }
  }
  if (side > 50) return best;

  // Phase B: axis phases chained from the best grid found so far.
  // The plain dynamics settle into a one-sided attractor (rows all
  // satisfied, ~55 columns violated): instead of restarting from the
  // marginals, keep the converged grid as the seed and let the stuck
  // axis drive while the satisfied axis only nudges, then swap.
  const phaseRounds = side <= 50 ? 4 : 4;
  const phaseSweeps = side <= 50 ? 260 : 300;
  for (let round = 0; round < phaseRounds; round++) {
    const drive = round % 2 === 0 ? 'C' : 'R';
    // Driving rows starts from the most column-consistent grid we
    // have; driving columns starts from the best grid overall.
    const seedGrid = drive === 'R' && bestC !== null && bestCBadC < bestBadC ? bestC : best;
    const initW = seedFromGrid(puzzle, state, seedGrid, margInit, 6144, 2, 6, 40 + round);
    const r = attempt(puzzle, state, initW, driveCfg(drive, phaseSweeps));
    if (r.solved) return r.grid;
    consider(r.grid);
    consider(r.bestByCols);
  }

  // Phase C (mid-size only): focused restarts from the best grid — a
  // weaker anchor and a harder shake on the violated lines than
  // phase B, with the plain equal-axis dynamics, as a diversity
  // source. The big puzzles skip it; their budget goes to phase D.
  if (side <= 50) {
    const restarts = 2;
    for (let k = 0; k < restarts; k++) {
      const initW = seedFromGrid(puzzle, state, best, margInit, 4096, 3, 10, 80 + k);
      const c = k % 2 === 0 ? { a: 128, f: 768 } : { a: 80, f: 1024 };
      const r = attempt(puzzle, state, initW, {
        aR: c.a, aC: c.a, fR: c.f, fC: c.f, aMax: 255, sweeps: 300, colFirst: k % 2 === 1,
      });
      if (r.solved) return r.grid;
      consider(r.grid);
      consider(r.bestByCols);
    }
  }

  // Phase D: consensus. The attempts' best grids include both
  // one-sided attractors (rows all satisfied / columns all
  // satisfied). Cells where the pool overwhelmingly agrees are
  // probably right even though no single grid is: fix them as hard
  // cells, propagate, and run the same dynamics on the much smaller
  // contested remainder. A threshold whose fixes contradict a clue
  // is detected by propagation and softened; a threshold whose
  // reduced problem still does not solve costs only its attempts.
  const solvedD = consensusPhase(puzzle, state, pool, consider);
  if (solvedD) return solvedD;
  return best;
}

// Try to finish the puzzle from the pool's consensus. Returns a
// solved grid or null. `consider` is solvePuzzle's keep-best tracker,
// fed with every grid this phase produces.
function consensusPhase(puzzle, state, pool, consider) {
  const { width: W, height: H } = puzzle;
  const side = Math.max(W, H);
  const n = pool.length;
  if (n < 3) return null;
  const votes = new Int16Array(W * H);
  for (const g of pool) {
    for (let i = 0; i < W * H; i++) {
      if (state[i] === UNKNOWN && g[i] === FILLED) votes[i]++;
    }
  }
  const thresholds = side <= 50 ? [1.0, 0.84, 0.68] : [1.0, 0.84];
  const tries = 2;
  for (let t = 0; t < thresholds.length; t++) {
    const th = thresholds[t];
    const st = Int8Array.from(state);
    let fixed = 0;
    for (let i = 0; i < W * H; i++) {
      if (state[i] !== UNKNOWN) continue;
      const frac = votes[i] / n;
      if (frac >= th) {
        st[i] = FILLED;
        fixed++;
      } else if (frac <= 1 - th) {
        st[i] = EMPTY;
        fixed++;
      }
    }
    if (fixed === 0) continue;
    const prop = propagate(puzzle, st);
    if (prop === null) continue; // consensus contradicted a clue: soften
    let unknowns = 0;
    for (let i = 0; i < W * H; i++) if (prop[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) {
      if (verify(puzzle, prop)) return prop;
      continue;
    }
    const marg2 = marginalInit(puzzle, prop);
    for (let k = 0; k < tries; k++) {
      const initW = Int32Array.from(marg2);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (prop[i] === UNKNOWN) initW[i] += hashPerturb(x, y, 120 + t * 8 + k) * 4;
        }
      }
      const cfg = k === 0
        ? { aR: 112, aC: 112, fR: 768, fC: 768, aMax: 255, sweeps: 300, colFirst: false }
        : driveCfg(t % 2 === 0 ? 'C' : 'R', 300);
      const r = attempt(puzzle, prop, initW, cfg);
      if (r.solved) return r.grid;
      consider(r.grid);
      consider(r.bestByCols);
    }
  }
  return null;
}

// ------------------------------------------------------------------- main

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
