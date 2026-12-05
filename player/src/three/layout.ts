// Geometry of the die: SM tiles in two banks around an L2 band, DRAM channels on the edges.
export const TILE = 3;
export const GAP = 0.7;
export const L2_DEPTH = 2.2;
export const SLOT_COLS = 8;
export const DRAM_PER_SIDE = 6;

export interface Layout {
  cols: number;
  rows: number;
  sm: { x: number; z: number }[];
  width: number;
  depth: number;
  dram: { x: number; z: number; side: -1 | 1 }[];
  slotRows: number;
}

export function makeLayout(smCount: number, warpsPerSM: number): Layout {
  const cols = Math.max(2, Math.ceil(Math.sqrt(smCount * 1.6)));
  let rows = Math.ceil(smCount / cols);
  if (rows % 2) rows += 1;
  const width = cols * TILE + (cols - 1) * GAP;
  const half = rows / 2;
  const depth = rows * TILE + (rows - 2) * GAP + L2_DEPTH + 2 * GAP;
  const sm = [];
  for (let i = 0; i < smCount; i++) {
    const r = Math.floor(i / cols), c = i % cols;
    const x = -width / 2 + TILE / 2 + c * (TILE + GAP);
    const top = r < half;
    const rr = top ? r : r - half;
    const zBank = top
      ? -L2_DEPTH / 2 - GAP - TILE / 2 - (half - 1 - rr) * (TILE + GAP)
      : L2_DEPTH / 2 + GAP + TILE / 2 + rr * (TILE + GAP);
    sm.push({ x, z: zBank });
  }
  const dram: Layout["dram"] = [];
  const span = depth - 2;
  for (const side of [-1, 1] as const)
    for (let k = 0; k < DRAM_PER_SIDE; k++)
      dram.push({ x: side * (width / 2 + 2.6), z: -span / 2 + (k + 0.5) * (span / DRAM_PER_SIDE), side });
  return { cols, rows, sm, width, depth, dram, slotRows: Math.ceil(warpsPerSM / SLOT_COLS) };
}

/** World position of lane `lane` of a warp in `slot` on SM `sm`. */
export function lanePos(L: Layout, sm: number, slot: number, lane: number, out: number[]) {
  const s = L.sm[sm];
  const cw = TILE / SLOT_COLS, cd = TILE / L.slotRows;
  const sx = slot % SLOT_COLS, sz = Math.floor(slot / SLOT_COLS);
  const lx = lane % 8, lz = Math.floor(lane / 8);
  out[0] = s.x - TILE / 2 + (sx + 0.5) * cw + (lx - 3.5) * (cw * 0.105);
  out[1] = 0;
  out[2] = s.z - TILE / 2 + (sz + 0.5) * cd + (lz - 1.5) * (cd * 0.2);
}

/** DRAM channel that serves a 128-byte segment. */
export function channelOf(segment: number) {
  return ((segment % (DRAM_PER_SIDE * 2)) + DRAM_PER_SIDE * 2) % (DRAM_PER_SIDE * 2);
}
