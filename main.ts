// A nonogram solver that answers a whole set of puzzles in one run.
//
// How it works, in plain terms: a puzzle is a grid where every row and
// column must match its list of block lengths. I keep three states per
// cell (unknown, empty, filled) and repeat two moves until nothing changes:
//   1. Line reasoning. For one row or column I work out, with a small
//      reachability table over (position, block, run length), which cells
//      are filled in EVERY placement that fits the known cells and which
//      are empty in every placement. Cells forced either way get written
//      in, and the crossing lines get re-checked.
//   2. Guessing, only when reasoning stalls. I pick the row or column with
//      the fewest possible placements left, try each placement in turn,
//      and recurse. If every line still has far too many placements, I
//      guess a single cell instead (filled first, then empty).
// Everything is in a fixed order, so two runs print byte-identical grids.
// The search also has a fixed node budget per puzzle, which keeps the
// total run inside the 60 second limit even on a stubborn puzzle.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Total wall clock the whole set may use; the set limit is 60 seconds.
const TOTAL_BUDGET_MS = Number(process.env.NONO_TOTAL_MS ?? 55_000);
// Fixed search budget per puzzle: the main guard, and it is deterministic
// (a wall-clock check only ever cuts in as a last resort). Probing has
// its own trial budget for the same reason: a wall-clock cut inside
// probing would leave a half-probed grid, and two runs could then
// disagree. With both budgets deterministic, a puzzle that fails ends
// on the same partial grid every run.
const NODE_BUDGET = Number(process.env.NONO_NODES ?? 1_500);
const PROBE_TRIAL_BUDGET = Number(process.env.NONO_PROBES ?? 600);
const BRANCH_CAP = 64;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(' ').map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Reachability tables for one line. F[b][i][r] says the first b blocks can
// sit inside the first i cells ending in a run of r filled cells of block
// b; B[b][i][r] says a full valid line can still be reached from there.
// counts[b][i][r] counts the ways to reach that state, capped, so the
// search can pick the line with the fewest placements left.
// Two-pass tables for one line, all O(length x blocks) with small
// constants. pref[x][b] says the first b blocks fit inside the first x
// cells; prefGap[x][b] adds that cell x-1 is empty (the separator before
// the next block). suff[x][b] says blocks b.. fit from cell x onward;
// suffGap[x][b] adds that cell x itself is empty. cnt[x][b] counts the
// placements of the first b blocks in the first x cells, capped, and
// cntGap[x][b] counts those whose cell x-1 is empty, so the search can
// pick the line with the fewest placements left.
// Two-pass tables for one line, all O(length x blocks) with small
// constants, kept in flat arrays so one line costs a handful of
// allocations instead of hundreds. pref[x][b] says the first b blocks
// fit inside the first x cells; prefGap[x][b] adds that cell x-1 is
// empty (the separator before the next block). suff[x][b] says blocks
// b.. fit from cell x onward; suffGap[x][b] adds that cell x itself is
// empty. cnt[x][b] counts the placements of the first b blocks in the
// first x cells, capped, and cntGap[x][b] counts those whose cell x-1
// is empty, so the search can pick the line with the fewest placements
// left. Tables are indexed x * (k + 1) + b.
interface LineTables {
  n: number;
  k: number;
  clues: number[];
  vals: Int8Array;
  pref: Uint8Array;
  prefGap: Uint8Array;
  suff: Uint8Array;
  suffGap: Uint8Array;
  placements: number;
  badFill: Uint16Array;
  // Suffix counts: ways to place blocks b.. from cell x onward, and the
  // same with cell x empty (the separator after a block). cntGap is the
  // prefix mirror: placements of the first b blocks in [0..x) whose cell
  // x-1 is empty. Together they give each cell's fill probability over
  // all placements of the line.
  cntSuff: Float64Array;
  cntSuffGap: Float64Array;
  cntGap: Float64Array;
}

function lineTables(vals: Int8Array, clues: number[]): LineTables {
  const n = vals.length;
  const k = clues.length;
  const w = k + 1;
  // Counts stay exact well past any line's placement total; only the
  // branch cap below (64) limits enumeration, never the counting.
  const CAP = 1e15;
  const badFill = new Uint16Array(n + 1);
  for (let i = 0; i < n; i++)
    badFill[i + 1] = badFill[i]! + (vals[i] === EMPTY ? 1 : 0);
  const segFill = (a: number, b: number): boolean =>
    badFill[b]! - badFill[a]! === 0;
  const pref = new Uint8Array((n + 1) * w);
  const prefGap = new Uint8Array((n + 1) * w);
  const suff = new Uint8Array((n + 1) * w);
  const suffGap = new Uint8Array((n + 1) * w);
  const cnt = new Float64Array((n + 1) * w);
  const cntGap = new Float64Array((n + 1) * w);
  const cntSuff = new Float64Array((n + 1) * w);
  const cntSuffGap = new Float64Array((n + 1) * w);
  pref[0] = 1;
  prefGap[0] = 1;
  cnt[0] = 1;
  cntGap[0] = 1;
  for (let x = 1; x <= n; x++) {
    for (let b = 0; b <= k; b++) {
      const at = x * w + b;
      const prev = (x - 1) * w + b;
      // Cell x-1 empty: placements in [0..x-1) carry over, ending in a gap.
      if (vals[x - 1] !== FILLED) {
        if (pref[prev]) prefGap[at] = 1;
        if (pref[prev]) pref[at] = 1;
        cntGap[at] = cnt[prev]!;
      }
      let c = cntGap[at]!;
      // Or block b-1 ends exactly on cell x-1, after a gap before it.
      if (b > 0) {
        const len = clues[b - 1]!;
        if (x >= len && segFill(x - len, x) && prefGap[(x - len) * w + b - 1]) {
          pref[at] = 1;
          c = Math.min(CAP, c + cntGap[(x - len) * w + b - 1]!);
        }
      }
      cnt[at] = Math.min(CAP, c);
    }
  }
  suff[n * w + k] = 1;
  suffGap[n * w + k] = 1;
  cntSuff[n * w + k] = 1;
  cntSuffGap[n * w + k] = 1;
  for (let x = n - 1; x >= 0; x--) {
    for (let b = 0; b <= k; b++) {
      const at = x * w + b;
      const next = (x + 1) * w + b;
      // Cell x empty: the blocks that fit from x+1 carry over.
      if (vals[x] !== FILLED && suff[next]) {
        suffGap[at] = 1;
        suff[at] = 1;
      }
      if (vals[x] !== FILLED) {
        cntSuffGap[at] = cntSuff[next]!;
        cntSuff[at] = cntSuff[next]!;
      }
      // Or block b starts exactly on cell x.
      if (b < k) {
        const len = clues[b]!;
        if (x + len <= n && segFill(x, x + len)) {
          if (x + len === n) {
            if (b + 1 === k) suff[at] = 1;
          } else if (suffGap[(x + len) * w + b + 1]) {
            suff[at] = 1;
          }
          if (x + len === n) {
            if (b + 1 === k)
              cntSuff[at] = Math.min(CAP, cntSuff[at]! + 1);
          } else {
            cntSuff[at] = Math.min(
              CAP,
              cntSuff[at]! + cntSuffGap[(x + len) * w + b + 1]!,
            );
          }
        }
      }
    }
  }
  return {
    n,
    k,
    clues,
    vals,
    pref,
    prefGap,
    suff,
    suffGap,
    placements: cnt[n * w + k]!,
    badFill,
    cntSuff,
    cntSuffGap,
    cntGap,
  };
}

// Cells forced by a line: -1 where the line still has a choice. A line
// with no placement at all comes back as all -2 (contradiction).
function forcedCells(t: LineTables): Int8Array {
  const out = new Int8Array(t.n).fill(UNKNOWN);
  if (t.placements === 0) return new Int8Array(t.n).fill(-2);
  const w = t.k + 1;
  const canEmpty = new Uint8Array(t.n);
  for (let j = 0; j < t.n; j++) {
    if (t.vals[j] === FILLED) continue;
    for (let b = 0; b <= t.k; b++) {
      if (t.pref[j * w + b] && t.suff[(j + 1) * w + b]) {
        canEmpty[j] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block can cover it: mark every cell of
  // every placeable block start with a difference array.
  const diff = new Int16Array(t.n + 1);
  for (let b = 0; b < t.k; b++) {
    const len = t.clues[b]!;
    for (let s = 0; s + len <= t.n; s++) {
      if (!t.prefGap[s * w + b]) continue;
      if (t.badFill[s + len]! - t.badFill[s]! !== 0) continue;
      const e = s + len;
      if (e === t.n ? b + 1 !== t.k : !t.suffGap[e * w + b + 1]) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let running = 0;
  for (let j = 0; j < t.n; j++) {
    running += diff[j]!;
    const canFill = running > 0;
    if (!canFill && !canEmpty[j]) return new Int8Array(t.n).fill(-2);
    if (canFill && !canEmpty[j]) out[j] = FILLED;
    else if (canEmpty[j] && !canFill) out[j] = EMPTY;
  }
  return out;
}

// How often each cell is filled across all placements of the line:
// the prefix counts before a block times the suffix counts after it,
// summed over every block that can cover the cell. Cells the line has
// already forced come back as 0 or 1; the rest guide which cell to guess
// (farthest from a half is the most biased guess) and which value to
// try first.
function fillFractions(t: LineTables): Float64Array {
  const out = new Float64Array(t.n);
  const w = t.k + 1;
  const total = t.placements;
  if (total === 0) return out;
  for (let b = 0; b < t.k; b++) {
    const len = t.clues[b]!;
    for (let s = 0; s + len <= t.n; s++) {
      // Block b sits on [s..s+len): prefix ways times suffix ways.
      const before = t.cntGap[s * w + b]!;
      if (before === 0) continue;
      const e = s + len;
      const after =
        e === t.n
          ? b + 1 === t.k
            ? 1
            : 0
          : t.cntSuffGap[e * w + b + 1]!;
      if (after === 0) continue;
      const ways = (before * after) / total;
      for (let j = s; j < e; j++) out[j] = out[j]! + ways;
    }
  }
  return out;
}
function listPlacements(t: LineTables, limit: number): number[][] {
  const out: number[][] = [];
  const cur = new Int8Array(t.n);
  const w = t.k + 1;
  const segFill = (a: number, b: number): boolean =>
    t.badFill[b]! - t.badFill[a]! === 0;
  const walk = (x: number, b: number, needGap: boolean): void => {
    if (out.length >= limit) return;
    if (x === t.n) {
      if (b === t.k) out.push(Array.from(cur));
      return;
    }
    if (needGap) {
      // The cell after a block must be empty.
      if (t.vals[x] !== FILLED && t.suff[(x + 1) * w + b]) {
        cur[x] = EMPTY;
        walk(x + 1, b, false);
      }
      return;
    }
    // Lay block b down starting here.
    if (b < t.k) {
      const len = t.clues[b]!;
      if (x + len <= t.n && segFill(x, x + len)) {
        const e = x + len;
        if (e === t.n ? b + 1 === t.k : t.suffGap[e * w + b + 1]) {
          for (let j = x; j < e; j++) cur[j] = FILLED;
          walk(e, b + 1, e < t.n);
        }
      }
    }
    if (out.length >= limit) return;
    // Or leave this cell empty.
    if (t.vals[x] !== FILLED && t.suff[(x + 1) * w + b]) {
      cur[x] = EMPTY;
      walk(x + 1, b, false);
    }
  };
  walk(0, 0, false);
  return out;
}

// Cheap check for a fully known line: do its blocks match the clues?
function lineMatches(vals: Int8Array, clues: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let j = 0; j < vals.length; j++) {
    if (vals[j] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clues.length || clues[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clues.length || clues[bi] !== run) return false;
    bi++;
  }
  return bi === clues.length;
}

class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  // Grid indices of each line: rows first, then columns.
  lines: number[][];
  nodes = 0;
  probeTrials = 0;
  maxDepth = 0;
  deadlineMs: number;

  constructor(p: Puzzle, deadlineMs: number) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
    this.lines = [];
    for (let y = 0; y < p.height; y++) {
      const idx: number[] = [];
      for (let x = 0; x < p.width; x++) idx.push(y * p.width + x);
      this.lines.push(idx);
    }
    for (let x = 0; x < p.width; x++) {
      const idx: number[] = [];
      for (let y = 0; y < p.height; y++) idx.push(y * p.width + x);
      this.lines.push(idx);
    }
    this.deadlineMs = deadlineMs;
  }

  lineValues(li: number): Int8Array {
    const idx = this.lines[li]!;
    const vals = new Int8Array(idx.length);
    for (let j = 0; j < idx.length; j++) vals[j] = this.grid[idx[j]!]!;
    return vals;
  }

  lineClues(li: number): number[] {
    return li < this.height ? this.rows[li]! : this.cols[li - this.height]!;
  }

  // Reason lines to a fixed point. With no seed, every line is checked;
  // a recursive call only re-checks the lines a guess touched, because
  // every other line was already at a fixed point and its cells did not
  // change. Returns 'solved' when no cell is unknown any more, 'stuck'
  // when reasoning cannot move, or 'contradiction' when some line has no
  // placement at all.
  propagate(seed?: number[]): 'solved' | 'stuck' | 'contradiction' {
    const total = this.lines.length;
    const queue: number[] = [];
    const inQueue = new Uint8Array(total);
    const settled = new Uint8Array(total);
    const seeds = seed ?? this.lines.map((_, li) => li);
    for (const li of seeds) {
      if (!inQueue[li]) {
        queue.push(li);
        inQueue[li] = 1;
      }
    }
    while (queue.length > 0) {
      const li = queue.pop()!;
      inQueue[li] = 0;
      if (settled[li]) continue;
      const vals = this.lineValues(li);
      // A line with nothing unknown left only needs one cheap check that
      // it really matches its clues, then it never needs work again.
      let hasUnknown = false;
      for (let j = 0; j < vals.length; j++)
        if (vals[j] === UNKNOWN) { hasUnknown = true; break; }
      if (!hasUnknown) {
        if (!lineMatches(vals, this.lineClues(li))) return 'contradiction';
        settled[li] = 1;
        continue;
      }
      const forced = forcedCells(lineTables(vals, this.lineClues(li)));
      if (forced[0] === -2) return 'contradiction';
      const idx = this.lines[li]!;
      for (let j = 0; j < idx.length; j++) {
        const v = forced[j]!;
        if (v === UNKNOWN) continue;
        const g = idx[j]!;
        if (this.grid[g] === UNKNOWN) {
          this.grid[g] = v;
          // The crossing line needs another look.
          const other =
            li < this.height
              ? this.height + (g % this.width)
              : Math.floor(g / this.width);
          if (!inQueue[other]) {
            queue.push(other);
            inQueue[other] = 1;
          }
        }
      }
    }
    for (let i = 0; i < this.grid.length; i++)
      if (this.grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  unknownCount(li: number): number {
    let c = 0;
    for (const g of this.lines[li]!) if (this.grid[g] === UNKNOWN) c++;
    return c;
  }

  // The line with the fewest placements left (two is the best a stalled
  // line can do), and that count. Counting placements is itself a DP
  // pass, so only the lines with the fewest unknowns get counted, fewest
  // first, and the count stops as soon as one looks branchable enough.
  // The line with the fewest placements left, counted exactly (not
  // capped at the branch limit), plus its tables so the caller can read
  // the cells' fill chances without recomputing them. Counting every
  // line each node costs more than it saves, so only the lines with the
  // fewest unknown cells are counted — a line with many unknowns left
  // almost never has the fewest placements.
  pickBranchLine(): { li: number; count: number; table: LineTables | null } {
    const unknowns = new Map<number, number>();
    for (let li = 0; li < this.lines.length; li++) {
      const u = this.unknownCount(li);
      if (u > 0) unknowns.set(li, u);
    }
    const candidates = [...unknowns.keys()];
    candidates.sort((a, b) => unknowns.get(a)! - unknowns.get(b)!);
    let bestLi = -1;
    let bestCount = Infinity;
    let bestTable: LineTables | null = null;
    for (const li of candidates.slice(0, 8)) {
      const t = lineTables(this.lineValues(li), this.lineClues(li));
      if (t.placements < bestCount) {
        bestCount = t.placements;
        bestLi = li;
        bestTable = t;
        if (bestCount <= 2) break;
      }
    }
    return { li: bestLi, count: bestCount, table: bestTable };
  }

  // Try one cell both ways on a scratch copy of the grid. Returns what
  // that trial came to; a solved trial keeps its grid.
  trial(
    cell: number,
    value: number,
  ): 'solved' | 'stuck' | 'contradiction' {
    this.probeTrials++;
    const saved = this.grid;
    this.grid = saved.slice();
    this.grid[cell] = value;
    const seed = [
      Math.floor(cell / this.width),
      this.height + (cell % this.width),
    ];
    const state = this.propagate(seed);
    if (state === 'solved') return 'solved';
    if (state === 'contradiction') {
      this.grid = saved;
      return 'contradiction';
    }
    this.grid = saved;
    return 'stuck';
  }

  // Probing: for every unknown cell of a line, try it filled and empty.
  // A value that contradicts proves the cell is the other way, so that
  // cell gets fixed for real. Returns 'solved' if a trial solved the
  // puzzle, 'contradiction' if both values of some cell contradict,
  // 'progress' if a cell was fixed, or 'none' if probing found nothing.
  probe(li: number): 'solved' | 'contradiction' | 'progress' | 'none' {
    const idx = this.lines[li]!;
    for (const cell of idx) {
      if (this.grid[cell] !== UNKNOWN) continue;
      if (this.probeTrials > PROBE_TRIAL_BUDGET) return 'none';
      const filled = this.trial(cell, FILLED);
      if (filled === 'solved') return 'solved';
      const empty = this.trial(cell, EMPTY);
      if (empty === 'solved') return 'solved';
      if (filled === 'contradiction' && empty === 'contradiction')
        return 'contradiction';
      if (filled === 'contradiction' || empty === 'contradiction') {
        const value = filled === 'contradiction' ? EMPTY : FILLED;
        this.grid[cell] = value;
        const state = this.propagate([
          Math.floor(cell / this.width),
          this.height + (cell % this.width),
        ]);
        if (state === 'solved') return 'solved';
        if (state === 'contradiction') return 'contradiction';
        return 'progress';
      }
    }
    return 'none';
  }

  // Probing over every line, most constrained first: for every unknown
  // cell of every line, try it filled and empty. A value that
  // contradicts proves the cell is the other way. Returns as probe()
  // does, stopping at the first deduction (the caller re-runs it).
  probeAll(): 'solved' | 'contradiction' | 'progress' | 'none' {
    const order: number[] = [];
    for (let li = 0; li < this.lines.length; li++) {
      if (this.unknownCount(li) > 0) order.push(li);
    }
    order.sort((a, b) => this.unknownCount(a) - this.unknownCount(b));
    for (const li of order) {
      const found = this.probe(li);
      if (found !== 'none') return found;
    }
    return 'none';
  }

  search(seed?: number[], depth = 0): boolean {
    this.nodes++;
    if (depth > this.maxDepth) this.maxDepth = depth;
    if (this.nodes > NODE_BUDGET) return false;
    if ((this.nodes & 63) === 0 && Date.now() > this.deadlineMs) return false;
    const state = this.propagate(seed);
    if (state === 'solved') return true;
    if (state === 'contradiction') return false;
    // Probe first: single-cell trials often fix cells that plain line
    // reasoning cannot. At the root the probe runs over every line,
    // most constrained first, inside a fixed trial budget (so the
    // result cannot depend on wall-clock timing); a couple of levels
    // down it only probes the most constrained line, where a fresh
    // guess is most likely to have opened a contradiction.
    let branch = this.pickBranchLine();
    if (depth === 0) {
      let deductions = 0;
      for (let round = 0; round < 20; round++) {
        const found = this.probeAll();
        if (found === 'solved') return true;
        if (found === 'contradiction') return false;
        if (found === 'none') break;
        deductions++;
      }
      const after = this.propagate();
      if (after === 'solved') return true;
      if (after === 'contradiction') return false;
      if (process.env.NONO_DEBUG) {
        let unknown = 0;
        for (let i = 0; i < this.grid.length; i++)
          if (this.grid[i] === UNKNOWN) unknown++;
        const b = this.pickBranchLine();
        console.error(
          `root: unknown=${unknown} deductions=${deductions} branchLi=${b.li} branchCount=${b.count}`,
        );
      }
      branch = this.pickBranchLine();
    } else if (depth <= 2 && branch.li >= 0) {
      const found = this.probe(branch.li);
      if (found === 'solved') return true;
      if (found === 'contradiction') return false;
      if (found === 'progress') {
        const after = this.propagate();
        if (after === 'solved') return true;
        if (after === 'contradiction') return false;
        branch = this.pickBranchLine();
      }
    }
    const bestLi = branch.li;
    const bestCount = branch.count;
    if (bestLi >= 0 && bestCount <= BRANCH_CAP && branch.table) {
      const t = branch.table;
      const idx = this.lines[bestLi]!;
      // Try the most likely placements first: a placement's score is
      // the sum of its cells' log chances, so the order follows what
      // the line's own placements say is probable.
      const frac = fillFractions(t);
      const places = listPlacements(t, bestCount);
      const scored = places.map((place) => {
        let score = 0;
        for (let j = 0; j < place.length; j++) {
          const f = Math.min(0.999999, Math.max(0.000001, frac[j]!));
          score += place[j] === FILLED ? Math.log(f) : Math.log(1 - f);
        }
        return { place, score };
      });
      scored.sort((a, b) => b.score - a.score);
      for (const { place } of scored) {
        const saved = this.grid.slice();
        const touched = new Set<number>([bestLi]);
        for (let j = 0; j < idx.length; j++) {
          const g = idx[j]!;
          if (this.grid[g] === UNKNOWN) {
            this.grid[g] = place[j]!;
            // The line crossing this cell has new information.
            touched.add(
              bestLi < this.height
                ? this.height + (g % this.width)
                : Math.floor(g / this.width),
            );
          }
        }
        if (this.search([...touched], depth + 1)) return true;
        this.grid = saved;
        if (this.nodes > NODE_BUDGET || Date.now() > this.deadlineMs)
          return false;
      }
      return false;
    }
    // No line narrows down enough to list: guess one cell of the most
    // constrained line — the one whose fill chance is FARTHEST from a
    // half, the most biased guess — and try its likelier value first.
    // A biased cell is usually right, and when it is right the line
    // reasoning cascades; an even split is a coin flip that strands
    // the search in a wrong subtree.
    if (bestLi < 0 || !branch.table) return false;
    const frac = fillFractions(branch.table);
    const idx = this.lines[bestLi]!;
    let cell = -1;
    let bestBias = -1;
    let cellFrac = 0.5;
    for (let j = 0; j < idx.length; j++) {
      const g = idx[j]!;
      if (this.grid[g] !== UNKNOWN) continue;
      const bias = Math.abs(frac[j]! - 0.5);
      if (bias > bestBias) {
        bestBias = bias;
        cell = g;
        cellFrac = frac[j]!;
      }
    }
    const cellSeed = [
      Math.floor(cell / this.width),
      this.height + (cell % this.width),
    ];
    const first = cellFrac >= 0.5 ? FILLED : EMPTY;
    for (const v of [first, 1 - first]) {
      const saved = this.grid.slice();
      this.grid[cell] = v;
      if (this.search(cellSeed, depth + 1)) return true;
      this.grid = saved;
      if (this.nodes > NODE_BUDGET || Date.now() > this.deadlineMs)
        return false;
    }
    return false;
  }
}

function gridMatches(p: Puzzle, grid: Int8Array): boolean {
  const blocks = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    const row: number[] = [];
    for (let x = 0; x < p.width; x++) row.push(grid[y * p.width + x]!);
    if (!same(blocks(row), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const col: number[] = [];
    for (let y = 0; y < p.height; y++) col.push(grid[y * p.width + x]!);
    if (!same(blocks(col), p.cols[x]!)) return false;
  }
  return true;
}

function main(): void {
  const started = Date.now();
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  // Smallest first: the easy puzzles finish in milliseconds, and the
  // hard ones then share what is left. Every puzzle gets the global
  // deadline as its wall-clock guard — the deterministic node and probe
  // budgets are what normally stop a search, so a slow machine cannot
  // change what a puzzle answers, only whether the last ones get tried.
  const sizes = new Map<string, number>();
  for (const id of ids) {
    const first = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')
      .split('\n')[0]!
      .split(' ')
      .map(Number);
    sizes.set(id, first[0]! * first[1]!);
  }
  ids.sort((a, b) => sizes.get(a)! - sizes.get(b)!);
  for (let n = 0; n < ids.length; n++) {
    const id = ids[n]!;
    const puzzle = parsePuzzle(
      readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'),
    );
    const solver = new Solver(puzzle, started + TOTAL_BUDGET_MS);
    const t0 = Date.now();
    const solved = solver.search();
    if (process.env.NONO_DEBUG) {
      console.error(
        `${id}: solved=${solved} nodes=${solver.nodes} probes=${solver.probeTrials} maxDepth=${solver.maxDepth} ms=${Date.now() - t0}`,
      );
    }
    let grid = solver.grid;
    if (solved && !gridMatches(puzzle, grid)) {
      // Should never happen: a "solved" grid that breaks a clue means a
      // bug, so answer with a plain empty grid rather than a wrong one.
      grid = new Int8Array(puzzle.width * puzzle.height).fill(EMPTY);
    }
    // When the search gives up, the partial grid is still a valid answer
    // file: its unknown cells are written empty below.
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        const v = grid[y * puzzle.width + x]!;
        row += v === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();






