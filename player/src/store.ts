import { create } from "zustand";
import type { Model } from "./trace/model";

export type Panel = "diagnosis" | "source" | "banks" | "coalescing" | "roofline" | "golf";

interface State {
  model: Model | null;
  traceId: string;
  pos: number; // fractional event index: the replay clock ("event order")
  playing: boolean;
  speed: number;
  selectedSM: number | null;
  followWarp: number | null;
  selectedLine: number | null;
  heat: boolean;
  muted: boolean;
  volume: number;
  soloWarp: number | null;
  panel: Panel;
  compare: Model | null; // optional "after" trace shown side by side
  set: (p: Partial<State>) => void;
  seek: (pos: number) => void;
}

export const useStore = create<State>((set, get) => ({
  model: null,
  traceId: "",
  pos: 0,
  playing: false,
  speed: 1,
  selectedSM: null,
  followWarp: null,
  selectedLine: null,
  heat: false,
  muted: true,
  volume: 0.6,
  soloWarp: null,
  panel: "diagnosis",
  compare: null,
  set: (p) => set(p),
  seek: (pos) => {
    const m = get().model;
    if (!m) return;
    set({ pos: Math.max(0, Math.min(m.ev.n - 1, pos)) });
  },
}));

/** 1x plays the whole trace in this many seconds. */
export const SECONDS_AT_1X = 30;

/** Replay position for a given model; a compare model follows the primary by progress. */
export function posFor(m: Model): number {
  const s = useStore.getState();
  const primary = s.model;
  if (!primary || primary === m) return s.pos;
  return (s.pos / Math.max(1, primary.ev.n - 1)) * (m.ev.n - 1);
}
