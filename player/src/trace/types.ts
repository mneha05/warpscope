export const EV = {
  GLOBAL_LOAD: 0,
  GLOBAL_STORE: 1,
  SHARED_LOAD: 2,
  SHARED_STORE: 3,
  BRANCH: 4,
  BARRIER_ARRIVE: 5,
  BARRIER_RELEASE: 6,
  EXIT: 7,
} as const;

export const EV_NAMES = [
  "global load", "global store", "shared load", "shared store",
  "branch", "barrier arrive", "barrier release", "exit",
];

export const RECORD_SIZE = 160;

export interface Finding {
  rule: string;
  severity: number;
  title: string;
  line: number | null;
  evidence: string;
  explanation: string;
  fix: string;
  worst_seq: number | null;
}

export interface LineStat {
  executions: number;
  avg_conflict: number | null;
  worst_conflict: number | null;
  coalescing: number | null;
  divergence: number | null;
  worst_seq: number | null;
  bytes_moved: number;
}

export interface Header {
  version: number;
  source: "nvbit" | "sim";
  gpu: {
    name: string; cc: string; sm_count: number; warps_per_sm: number;
    peak_gbps: number; peak_gflops: number; clock_ghz?: number;
  };
  kernel: {
    name: string; file: string; source: string; grid: number[]; block: number[];
    smem_bytes: number; params?: Record<string, number>;
  };
  instrs: { id: number; sass: string; line: number | null; kind: string }[];
  measurements: { time_ms: number; bytes: number; flops: number; cycles?: number; modeled?: boolean };
  derived: {
    lines: Record<string, LineStat>;
    warps: { warps: number; max_resident_per_sm: number; avg_span: number };
    totals: {
      events: number; coalescing: number; avg_conflict: number; bank_conflict_events: number;
      divergent_branches: number; branches: number; barriers: number; bytes_moved: number;
      global_accesses: number; shared_accesses: number; simt_efficiency?: number;
    };
    findings: Finding[];
  };
  chunks: { offset: number; csize: number; count: number; seq0: number }[];
  event_count: number;
  record_size: number;
}

/** Column-oriented events, shared by every view. */
export interface Events {
  n: number;
  seq: Uint32Array;
  sm: Uint16Array;
  warp: Uint16Array;
  instr: Uint32Array;
  type: Uint8Array;
  degree: Uint8Array;
  sectors: Uint8Array;
  segments: Uint8Array;
  mask: Uint32Array;
  cta: Uint32Array;
  base: Float64Array;
  offsets: Int32Array; // n * 32
}

export interface TraceIndexEntry {
  id: string;
  file: string;
  kernel: string;
  events: number;
  bytes: number;
  time_ms: number;
  findings: string[];
  coalescing: number;
  avg_conflict: number;
}
