// Nonogram solver, generation 2.
// Original code, written from the team blueprint (Groq gpt-oss-120b + Cloudflare gpt-oss-120b):
// exact DP line solver (shared scratch, no per-call allocation), propagation to a fixed
// point with seeded dirty lines, probing at stuck nodes (most-constrained line only),
// depth-first search over the most-constrained line. Deterministic: work budgets count
// line solves, never the clock. Node 22, no dependencies, reads only /input, writes /output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NONO_DEBUG === '1';

// Work budgets, counted in line solves. Tuned per generation from measured time.
// Practice set: the six solvable instances need at most 74k lines each; the four
// 60-70 instances do not solve even at 2,000,000 lines, so capping them protects
// the 60 s wall (a timeout scores 0 on everything). Target total wall ~20 s local.
const LINE_BUDGET_PER_INSTANCE = Number(process.env.NONO_LINE_BUDGET ?? 150000);
const LINE_BUDGET_TOTAL = Number(process.env.NONO_LINE_BUDGET_TOTAL ?? 800000);
// Probe mode: 'nodes' probes at every stuck DFS node; 'root' probes only at the
// root (before any branching), leaving the whole budget to DFS afterwards.
const PROBE_MODE = process.env.NONO_PROBE_MODE ?? 'nodes';
// Max probe trials (one cell, both values) per instance. Probing stops after this.
const PROBE_TRIALS_PER_INSTANCE = Number(process.env.NONO_PROBE_TRIALS ?? 60000);

let budgetLeft = 0;
let totalLeft = LINE_BUDGET_TOTAL;
let probeTrialsLeft = 0;
let debugLines = 0;
let debugNodes = 0;
let debugProbes = 0;

// Shared scratch for solveLine, sized for the largest line (L=70, k<=35).
const MAXL = 70;
const MAXK = 35;
const SCR = {
  eb: new Int32Array(MAXL + 1),
  fb: new Int32Array(MAXL + 1),
  fwd: new Uint8Array((MAXK + 1) * (MAXL + 1)),
  bwd: new Uint8Array((MAXK + 1) * (MAXL + 2)),
  ce: new Uint8Array(MAXL),
  fm: new Int32Array(MAXL + 1),
};

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (s) => (s === undefined || s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  // A short file (missing clue lines) pads with empty clues instead of crashing:
  // the entry must always write valid-format output, never die mid-run.
  while (lines.length < 1 + h + w) lines.push('0');
  return {
    w, h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// Solve one line exactly. `line` holds 0/1/2 per cell, `clue` the block lengths.
// Writes every cell all consistent placements agree on into `out` (0 = still free).
// Returns false on contradiction. Uses shared scratch (single-threaded, sequential).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const { eb: emptyBefore, fb: filledBefore, fwd, bwd, ce: canEmpty, fm: fillMark } = SCR;
  // The DP tables are indexed with this call's stride (L+1 / L+2), so stale
  // values from a call with a different line length would alias in. Clear all.
  fwd.fill(0);
  bwd.fill(0);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no blocks fit in an empty prefix (scratch reuse: never written by the loop below)
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // blocks do not fit in an empty suffix (scratch reuse: never written by the loop below)
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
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
    if (line[c] !== UNKNOWN) { out[c] = line[c]; continue; }
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Shared scratch for propagate, sized for the largest grid (70x70).
const PROP = {
  rowDirty: new Uint8Array(MAXL),
  colDirty: new Uint8Array(MAXL),
  rowBuf: new Int8Array(MAXL),
  rowOut: new Int8Array(MAXL),
  colBuf: new Int8Array(MAXL),
  colOut: new Int8Array(MAXL),
};

// Whether a fully known line's cells match its clue exactly (direct run count,
// no DP). Used to catch a contradiction in a full line early: propagate skips
// full lines for solving, but a crossing set can make one wrong, and catching
// it here prunes the search instead of waiting for the final verify.
function lineMatches(line, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else {
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Propagate to a fixed point. Mutates grid. Returns {status, exhausted}.
// seedY/seedX optionally restrict the initial dirty lines to one row/column
// (used by probe trials, where only one cell changed).
function propagate(puz, grid, seedY = -1, seedX = -1) {
  const { w: W, h: H, rows, cols } = puz;
  const { rowDirty, colDirty } = PROP;
  // NOTE: PROP buffers are MAXL long; solveLine uses line.length, so pass
  // subarrays of the exact row/column length, never the whole buffer.
  const rowBuf = PROP.rowBuf.subarray(0, W);
  const rowOut = PROP.rowOut.subarray(0, W);
  const colBuf = PROP.colBuf.subarray(0, H);
  const colOut = PROP.colOut.subarray(0, H);
  rowDirty.fill(0, 0, H);
  colDirty.fill(0, 0, W);
  if (seedY < 0 && seedX < 0) { rowDirty.fill(1, 0, H); colDirty.fill(1, 0, W); }
  else { if (seedY >= 0) rowDirty[seedY] = 1; if (seedX >= 0) colDirty[seedX] = 1; }
  const spend = () => {
    if (budgetLeft <= 0 || totalLeft <= 0) return false;
    budgetLeft--;
    totalLeft--;
    debugLines++;
    return true;
  };
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) {
        if (!lineMatches(rowBuf, rows[y])) return { status: 'contradiction', exhausted: false };
        continue;
      }
      if (!spend()) return { status: 'stuck', exhausted: true };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', exhausted: false };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) {
        if (!lineMatches(colBuf, cols[x])) return { status: 'contradiction', exhausted: false };
        continue;
      }
      if (!spend()) return { status: 'stuck', exhausted: true };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', exhausted: false };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', exhausted: false };
  return { status: verify(puz, grid) ? 'solved' : 'contradiction', exhausted: false };
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Whether a full grid (no unknown cell) satisfies every clue. A full line is
// skipped by propagate's dirty loop, so a full grid is only solved when it verifies.
function verify(puz, grid) {
  const { w: W, h: H, rows, cols } = puz;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// The line (row or column) with the fewest unknown cells (>0). Returns
// {isRow, index, cells} where cells are the flat indices of its unknown cells.
function mostConstrainedLine(puz, grid) {
  const { w: W, h: H } = puz;
  let best = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) { bestCount = n; best = { isRow: true, index: y }; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) { bestCount = n; best = { isRow: false, index: x }; }
  }
  if (!best) return null;
  const cells = [];
  if (best.isRow) {
    for (let x = 0; x < W; x++) if (grid[best.index * W + x] === UNKNOWN) cells.push(best.index * W + x);
  } else {
    for (let y = 0; y < H; y++) if (grid[y * W + best.index] === UNKNOWN) cells.push(y * W + best.index);
  }
  best.cells = cells;
  return best;
}

// Full probing: one pass over every unknown cell (row-major, deterministic),
// each tried filled and empty with seeded propagation. A value that contradicts
// fixes the cell to the other value; cells both trials agree on are fixed too.
// Mutates grid. Returns 'solved' | 'progress' | 'none' | 'contradiction' | 'exhausted'.
// Stops early when the per-instance probe-trial budget runs out.
function probe(puz, grid) {
  const { w: W } = puz;
  if (probeTrialsLeft <= 0) return 'none';
  let anyProgress = false;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    if (probeTrialsLeft <= 0) break;
    probeTrialsLeft--;
    debugProbes++;
    const y = (cell / W) | 0;
    const x = cell % W;
    const outcomes = [];
    let contradictionCount = 0;
    for (const v of [FILLED, EMPTY]) {
      const t = grid.slice();
      t[cell] = v;
      const r = propagate(puz, t, y, x);
      if (r.exhausted) return 'exhausted';
      if (r.status === 'contradiction') { contradictionCount++; outcomes.push(null); }
      else outcomes.push(t);
    }
    if (contradictionCount === 2) return 'contradiction';
    if (contradictionCount === 1) {
      const survivor = outcomes[0] ?? outcomes[1];
      grid.set(survivor);
      anyProgress = true;
      let solved = true;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { solved = false; break; }
      if (solved) return 'solved';
      continue;
    }
    const [a, b] = outcomes;
    if (a && b) {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) { grid[i] = a[i]; anyProgress = true; }
      }
    }
  }
  return anyProgress ? 'progress' : 'none';
}

function solveInstance(puz) {
  const { w: W, h: H } = puz;
  const start = new Int8Array(W * H);
  let best = start.slice();
  let bestUnknown = W * H;
  let outOfWork = false;
  budgetLeft = LINE_BUDGET_PER_INSTANCE;
  probeTrialsLeft = PROBE_TRIALS_PER_INSTANCE;
  debugLines = 0;
  debugNodes = 0;
  debugProbes = 0;
  const visit = (grid, depth) => {
    if (outOfWork) return false;
    debugNodes++;
    const g = grid.slice();
    for (;;) {
      const r = propagate(puz, g);
      if (r.exhausted) { outOfWork = true; return false; }
      if (r.status === 'contradiction') return false;
      if (r.status === 'solved') { best = g; bestUnknown = 0; return true; }
      if (PROBE_MODE === 'root' && depth > 0) break;
      const p = probe(puz, g);
      if (p === 'solved') { best = g; bestUnknown = 0; return true; }
      if (p === 'exhausted') { outOfWork = true; return false; }
      if (p === 'contradiction') return false;
      if (p === 'none') break;
    }
    const u = countUnknown(g);
    if (u < bestUnknown) { best = g.slice(); bestUnknown = u; }
    const line = mostConstrainedLine(puz, g);
    if (!line) return false;
    const cell = line.cells[0];
    for (const v of [FILLED, EMPTY]) {
      const child = g.slice();
      child[cell] = v;
      if (visit(child, depth + 1)) return true;
      if (outOfWork) return false;
    }
    return false;
  };
  const solved = visit(start, 0);
  return { grid: best, solved, unknown: bestUnknown, outOfWork, lines: debugLines, nodes: debugNodes, probes: debugProbes };
}

export { solveLine, propagate, parsePuzzle, verify, probe, solveInstance, UNKNOWN, FILLED, EMPTY };
export function debugSetBudgets(per, total) { budgetLeft = per; totalLeft = total; probeTrialsLeft = 1000000000; }

if (process.argv[1] && process.argv[1].endsWith('main.ts')) {
for (const id of readdirSync(INPUT).sort()) {
  const puz = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const res = solveInstance(puz);
  if (DEBUG) {
    process.stderr.write(`${id} ${puz.w}x${puz.h} solved=${res.solved} unknown=${res.unknown} oow=${res.outOfWork} lines=${res.lines} nodes=${res.nodes} probes=${res.probes}\n`);
  }
  const lines = [];
  for (let y = 0; y < puz.h; y++) {
    let s = '';
    for (let x = 0; x < puz.w; x++) s += res.grid[y * puz.w + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
}
