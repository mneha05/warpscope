/// <reference lib="webworker" />
// Fetches a .wscope trace, decompresses chunks with zstd (WASM-free fzstd) and
// decodes fixed-size records into column arrays. Runs off the UI thread.
import { decompress } from "fzstd";
import type { Header } from "../trace/types";
import { RECORD_SIZE } from "../trace/types";

const MAGIC = [0x57, 0x53, 0x43, 0x4f, 0x50, 0x45, 0x00, 0x01];

function decodeChunk(buf: Uint8Array, count: number) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const out = {
    seq: new Uint32Array(count), sm: new Uint16Array(count), warp: new Uint16Array(count),
    instr: new Uint32Array(count), type: new Uint8Array(count), degree: new Uint8Array(count),
    sectors: new Uint8Array(count), segments: new Uint8Array(count), mask: new Uint32Array(count),
    cta: new Uint32Array(count), base: new Float64Array(count), offsets: new Int32Array(count * 32),
  };
  for (let i = 0; i < count; i++) {
    const o = i * RECORD_SIZE;
    out.seq[i] = dv.getUint32(o, true);
    out.sm[i] = dv.getUint16(o + 4, true);
    out.warp[i] = dv.getUint16(o + 6, true);
    out.instr[i] = dv.getUint32(o + 8, true);
    out.type[i] = buf[o + 12];
    out.degree[i] = buf[o + 13];
    out.sectors[i] = buf[o + 14];
    out.segments[i] = buf[o + 15];
    out.mask[i] = dv.getUint32(o + 16, true);
    out.cta[i] = dv.getUint32(o + 20, true);
    out.base[i] = Number(dv.getBigUint64(o + 24, true));
    for (let l = 0; l < 32; l++) out.offsets[i * 32 + l] = dv.getInt32(o + 32 + l * 4, true);
  }
  return out;
}

self.onmessage = async (e: MessageEvent<{ url?: string; buffer?: ArrayBuffer }>) => {
  try {
    const bytes = e.data.buffer
      ? new Uint8Array(e.data.buffer)
      : new Uint8Array(await (await fetch(e.data.url!)).arrayBuffer());
    for (let i = 0; i < 8; i++) if (bytes[i] !== MAGIC[i]) throw new Error("not a .wscope file");
    const hlen = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
    const header: Header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + hlen)));
    const start = 12 + hlen;
    self.postMessage({ kind: "header", header });
    for (let c = 0; c < header.chunks.length; c++) {
      const ch = header.chunks[c];
      const raw = decompress(bytes.subarray(start + ch.offset, start + ch.offset + ch.csize));
      const cols = decodeChunk(raw, ch.count);
      const transfer = Object.values(cols).map((a) => (a as ArrayBufferView).buffer as ArrayBuffer);
      self.postMessage({ kind: "chunk", index: c, total: header.chunks.length, cols }, transfer);
    }
    self.postMessage({ kind: "done" });
  } catch (err) {
    self.postMessage({ kind: "error", message: String(err) });
  }
};
