// Fast drop-in for makefun-diff 1.0.0: returns exactly what its diffPatch returns,
// via the same rule (common prefix/suffix, then Myers's greedy search with the
// deletion-preferred tie-break, no edge-diagonal pruning), computed over line ids
// with a flat Int32Array V-history instead of per-step path objects.
//
// Lines: cut after every "\n" only; a last line without "\n" is a line too.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/**
 * The V-history buffer, reused across cases: one flat Int32Array holding every
 * row, row d starting at d*d. It is allocated once at module load and only
 * replaced between searches (never while one runs): growing it mid-search
 * costs ~2x, the fresh pages faulting in and the optimiser losing the array.
 * It supports edit distances up to VCAP; a larger search restarts once with a
 * buffer twice as deep (see myersForward).
 */
let VCAP = 4096;
let VBUF = new Int32Array((VCAP + 1) * (VCAP + 1));

/** Split text into lines, each keeping its "\n" except possibly the last. */
function splitLines(text) {
  const lines = [];
  let start = 0;
  for (;;) {
    const i = text.indexOf('\n', start);
    if (i < 0) break;
    lines.push(text.slice(start, i + 1));
    start = i + 1;
  }
  if (start < text.length) lines.push(text.slice(start));
  return lines;
}

/**
 * Myers forward search over id arrays A (length N) and B (length M).
 * Returns { D, V } where V is the shared flat buffer holding every row: row d
 * starts at d*d and holds x (old lines consumed, -1 when unreachable) at slot
 * k+d for k in [-d, d] step 2. Only the diagonal k = N-M can reach both ends,
 * so the search stops the first d whose row has x = N there. Returns null when
 * the search would outgrow the buffer, so the caller can restart it deeper.
 */
function myersForwardTry(A, B, N, M, V) {
  const kEnd = N - M;
  // d = 0: the initial snake from (0, 0).
  let x = 0;
  while (x < N && x < M && A[x] === B[x]) x++;
  V[0] = x;
  if (x === N && x === M) return { D: 0, V };
  for (let d = 1; ; d++) {
    if ((d + 1) * (d + 1) > V.length) return null;
    const base = d * d;
    const pbase = (d - 1) * (d - 1);
    const poff = d - 1;
    // Two regions: for k < kEnd a deletion can never run past the old text
    // (its diagonal is below kEnd, so its x is below N), and for k >= kEnd an
    // insertion can never run past the new text (its y is at most M). Each
    // region therefore drops one bounds check per cell.
    let k = -d;
    for (; k < kEnd && k <= d; k += 2) {
      const pd = k - 1 >= -(d - 1) ? V[pbase + (k - 1) + poff] : -1;
      const pi = k + 1 <= d - 1 ? V[pbase + (k + 1) + poff] : -1;
      let nx;
      if (pd >= 0 && pi >= 0) {
        if (pd + 1 >= pi) nx = pd + 1;
        else if (pi - k <= M) nx = pi;
        else nx = pd + 1;
      } else if (pd >= 0) nx = pd + 1;
      else if (pi >= 0 && pi - k <= M) nx = pi;
      else { V[base + k + d] = -1; continue; }
      let y = nx - k;
      while (nx < N && y < M && A[nx] === B[y]) { nx++; y++; }
      V[base + k + d] = nx;
    }
    for (; k <= d; k += 2) {
      const pd = k - 1 >= -(d - 1) ? V[pbase + (k - 1) + poff] : -1;
      const pi = k + 1 <= d - 1 ? V[pbase + (k + 1) + poff] : -1;
      let nx;
      if (pd >= 0 && pi >= 0) {
        if (pd < N && pd + 1 >= pi) nx = pd + 1;
        else nx = pi;
      } else if (pd >= 0 && pd < N) nx = pd + 1;
      else if (pi >= 0) nx = pi;
      else { V[base + k + d] = -1; continue; }
      let y = nx - k;
      while (nx < N && y < M && A[nx] === B[y]) { nx++; y++; }
      V[base + k + d] = nx;
      if (k === kEnd && nx === N) return { D: d, V };
    }
  }
}

/** myersForwardTry, restarting once per growth with a buffer twice as deep. */
function myersForward(A, B, N, M) {
  for (;;) {
    const r = myersForwardTry(A, B, N, M, VBUF);
    if (r !== null) return r;
    VCAP *= 2;
    VBUF = new Int32Array((VCAP + 1) * (VCAP + 1));
  }
}

/**
 * Rebuild the edit script from the V-history: walk back from (N, M), at each
 * depth re-applying the forward pass's own predecessor choice, and collect the
 * runs (kind, count) in forward order, adjacent same-kind runs merged.
 */
function myersRuns(A, B, N, M, D, V) {
  const rev = [];
  let x = N;
  let y = M;
  for (let d = D; d >= 1; d--) {
    const k = x - y;
    const pbase = (d - 1) * (d - 1);
    const poff = d - 1;
    let pd = -1;
    let pi = -1;
    if (k - 1 >= -(d - 1)) pd = V[pbase + (k - 1) + poff];
    if (k + 1 <= d - 1) pi = V[pbase + (k + 1) + poff];
    const canR = pd >= 0 && pd < N;
    const canA = pi >= 0 && pi - k <= M;
    let xPre;
    let yPre;
    let kind;
    if (canR && (!canA || pd + 1 >= pi)) {
      kind = DELETE;
      xPre = pd + 1;
      yPre = pd + 1 - k;
    } else {
      kind = INSERT;
      xPre = pi;
      yPre = pi - k;
    }
    const s = x - xPre;
    if (s > 0) rev.push([KEEP, s]);
    rev.push([kind, 1]);
    if (kind === DELETE) { x = xPre - 1; y = yPre; }
    else { x = xPre; y = yPre - 1; }
  }
  if (x > 0) rev.push([KEEP, x]);
  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const c = rev[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === c[0]) last[1] += c[1];
    else runs.push([c[0], c[1]]);
  }
  return runs;
}

/** A line as the patch writes it: op + line, plus "%" when it had no newline. */
function written(op, line) {
  return line.charCodeAt(line.length - 1) === 10 ? op + line : op + line + '\n%\n';
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = splitLines(input.old);
  const b = splitLines(input.new);
  const n = a.length;
  const m = b.length;

  // Intern every distinct line to an integer id; equality is string equality.
  const ids = new Map();
  const ai = new Int32Array(n);
  const bi = new Int32Array(m);
  let nextId = 0;
  for (let i = 0; i < n; i++) {
    let id = ids.get(a[i]);
    if (id === undefined) { id = nextId++; ids.set(a[i], id); }
    ai[i] = id;
  }
  for (let i = 0; i < m; i++) {
    let id = ids.get(b[i]);
    if (id === undefined) { id = nextId++; ids.set(b[i], id); }
    bi[i] = id;
  }

  // Common prefix, then common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && ai[prefix] === bi[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && ai[n - 1 - suffix] === bi[m - 1 - suffix]) suffix++;
  const n2 = n - prefix - suffix;
  const m2 = m - prefix - suffix;

  const runs = [];
  if (prefix > 0) runs.push([KEEP, prefix]);
  if (n2 > 0 || m2 > 0) {
    const A = ai.subarray(prefix, prefix + n2);
    const B = bi.subarray(prefix, prefix + m2);
    const { D, V } = myersForward(A, B, n2, m2);
    const mid = myersRuns(A, B, n2, m2, D, V);
    for (let i = 0; i < mid.length; i++) {
      const c = mid[i];
      const last = runs[runs.length - 1];
      if (last !== undefined && last[0] === c[0]) last[1] += c[1];
      else runs.push(c);
    }
  }
  if (suffix > 0) {
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === KEEP) last[1] += suffix;
    else runs.push([KEEP, suffix]);
  }

  // Change runs: each a stretch of deletions and insertions between kept lines.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < runs.length; i++) {
    const kind = runs[i][0];
    const count = runs[i][1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // Hunks: change runs at most 6 kept lines apart share one.
  const hunks = [];
  for (let i = 0; i < changes.length; i++) {
    const c = changes[i];
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (let hi = 0; hi < hunks.length; hi++) {
    const h = hunks[hi];
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = 0; ci < h.length; ci++) {
      const c = h[ci];
      for (; at < c.o; at++) out.push(written('=', a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', a[at]));
  }
  return out.join('');
}
