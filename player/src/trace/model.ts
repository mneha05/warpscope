// Precomputed, read-only structures every view queries per frame.
import { EV, type Events, type Header } from "./types";

export const STATE = { IDLE: 0, ISSUE: 1, MEMORY: 2, BARRIER: 3, DONE: 4 } as const;

export interface Model {
  header: Header;
  ev: Events;
  nWarps: number;
  warpFirst: Int32Array; // first event index per warp
  warpLast: Int32Array;
  warpSM: Int16Array;
  warpSlot: Int16Array; // stable slot on its SM (0..warps_per_sm-1)
  warpEvents: Int32Array[]; // event indices per warp, ascending
  // per event: index of the barrier release that ends it (for arrive) else -1
  releaseOf: Int32Array;
  lineOf: Int32Array; // per instr id -> source line or -1
  globalIdx: Int32Array; // indices of global events
  sharedIdx: Int32Array;
  activityMax: number;
}

export function popcount(x: number) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

export function buildModel(header: Header, ev: Events): Model {
  const n = ev.n;
  let nWarps = 0;
  for (let i = 0; i < n; i++) if (ev.warp[i] + 1 > nWarps) nWarps = ev.warp[i] + 1;
  const warpFirst = new Int32Array(nWarps).fill(-1);
  const warpLast = new Int32Array(nWarps).fill(-1);
  const warpSM = new Int16Array(nWarps);
  const counts = new Int32Array(nWarps);
  for (let i = 0; i < n; i++) {
    const w = ev.warp[i];
    if (warpFirst[w] < 0) warpFirst[w] = i;
    warpLast[w] = i;
    warpSM[w] = ev.sm[i];
    counts[w]++;
  }
  const warpEvents = Array.from({ length: nWarps }, (_, w) => new Int32Array(counts[w]));
  const fill = new Int32Array(nWarps);
  const releaseOf = new Int32Array(n).fill(-1);
  const pendingArrive = new Int32Array(nWarps).fill(-1);
  const g: number[] = [], s: number[] = [];
  for (let i = 0; i < n; i++) {
    const w = ev.warp[i];
    warpEvents[w][fill[w]++] = i;
    const t = ev.type[i];
    if (t === EV.BARRIER_ARRIVE) pendingArrive[w] = i;
    else if (t === EV.BARRIER_RELEASE && pendingArrive[w] >= 0) {
      releaseOf[pendingArrive[w]] = i;
      pendingArrive[w] = -1;
    }
    if (t === EV.GLOBAL_LOAD || t === EV.GLOBAL_STORE) g.push(i);
    else if (t === EV.SHARED_LOAD || t === EV.SHARED_STORE) s.push(i);
  }
  // stable slots: per SM, greedily reuse the slot of a retired warp
  const spm = header.gpu.warps_per_sm;
  const warpSlot = new Int16Array(nWarps);
  const order = Array.from({ length: nWarps }, (_, w) => w).filter((w) => warpFirst[w] >= 0)
    .sort((a, b) => warpFirst[a] - warpFirst[b]);
  const slotFreeAt: number[][] = Array.from({ length: header.gpu.sm_count }, () => new Array(spm).fill(-1));
  for (const w of order) {
    const slots = slotFreeAt[warpSM[w]];
    let best = 0;
    for (let k = 0; k < spm; k++) if (slots[k] < warpFirst[w]) { best = k; break; }
    slots[best] = warpLast[w];
    warpSlot[w] = best;
  }
  const lineOf = new Int32Array(header.instrs.length + 1).fill(-1);
  header.instrs.forEach((ins) => (lineOf[ins.id] = ins.line ?? -1));
  return {
    header, ev, nWarps, warpFirst, warpLast, warpSM, warpSlot, warpEvents, releaseOf, lineOf,
    globalIdx: Int32Array.from(g), sharedIdx: Int32Array.from(s),
    activityMax: Math.max(4, (n / header.gpu.sm_count) * 0.02),
  };
}

/** Last event index of warp w at or before position p, or -1. */
export function warpCursor(m: Model, w: number, p: number): number {
  const arr = m.warpEvents[w];
  let lo = 0, hi = arr.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= p) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

export function warpState(m: Model, w: number, p: number): number {
  if (m.warpFirst[w] < 0 || p < m.warpFirst[w]) return STATE.IDLE;
  if (p >= m.warpLast[w]) return STATE.DONE;
  const k = warpCursor(m, w, p);
  const i = m.warpEvents[w][k];
  const t = m.ev.type[i];
  if (t === EV.BARRIER_ARRIVE) return STATE.BARRIER;
  if (t === EV.GLOBAL_LOAD) {
    const next = m.warpEvents[w][k + 1];
    if (next !== undefined && next - i > 24) return STATE.MEMORY;
  }
  return STATE.ISSUE;
}

/** Binary search: first index in a sorted index array that is > p. */
export function upperBound(arr: Int32Array, p: number) {
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= p) lo = mid + 1; else hi = mid;
  }
  return lo;
}
