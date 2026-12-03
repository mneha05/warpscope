import type { Events, Header } from "./types";
import DecoderWorker from "../worker/decoder.worker?worker";

export interface LoadProgress { header?: Header; loaded: number; total: number }

export function loadTrace(
  src: { url: string } | { buffer: ArrayBuffer },
  onProgress?: (p: LoadProgress) => void,
): Promise<{ header: Header; events: Events }> {
  return new Promise((resolve, reject) => {
    const worker = new DecoderWorker();
    let header: Header;
    const parts: any[] = [];
    worker.onmessage = (e) => {
      const d = e.data;
      if (d.kind === "header") {
        header = d.header;
        onProgress?.({ header, loaded: 0, total: header.chunks.length });
      } else if (d.kind === "chunk") {
        parts[d.index] = d.cols;
        onProgress?.({ header, loaded: d.index + 1, total: d.total });
      } else if (d.kind === "done") {
        worker.terminate();
        resolve({ header, events: concat(parts) });
      } else if (d.kind === "error") {
        worker.terminate();
        reject(new Error(d.message));
      }
    };
    if ("buffer" in src) worker.postMessage({ buffer: src.buffer }, [src.buffer]);
    else worker.postMessage({ url: new URL(src.url, location.href).href });
  });
}

function concat(parts: any[]): Events {
  const n = parts.reduce((a, p) => a + p.seq.length, 0);
  const keys = ["seq", "sm", "warp", "instr", "type", "degree", "sectors", "segments", "mask", "cta", "base", "offsets"];
  const out: any = { n };
  for (const k of keys) {
    const Ctor = parts[0]?.[k]?.constructor ?? Uint32Array;
    const len = k === "offsets" ? n * 32 : n;
    const arr = new Ctor(len);
    let o = 0;
    for (const p of parts) { arr.set(p[k], o); o += p[k].length; }
    out[k] = arr;
  }
  return out as Events;
}
