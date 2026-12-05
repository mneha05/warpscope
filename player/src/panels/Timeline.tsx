import { useEffect, useMemo, useRef } from "react";
import { useStore } from "../store";
import { EV } from "../trace/types";
import type { Model } from "../trace/model";

const COLORS: [number, number, number][] = [
  [10, 14, 26],    // idle
  [34, 211, 238],  // issue
  [251, 191, 36],  // memory
  [192, 132, 252], // barrier
];

/** Warp x event-order raster: every warp a row, colored by state. Click or drag to seek. */
export function Timeline({ model }: { model: Model }) {
  const ref = useRef<HTMLCanvasElement>(null!);
  const W = 1400;
  const rows = Math.min(model.nWarps, 140);
  const image = useMemo(() => {
    const ev = model.ev;
    const acc = new Float32Array(rows * W * 4);
    const perRow = model.nWarps / rows;
    const scale = W / ev.n;
    for (let w = 0; w < model.nWarps; w++) {
      const r = Math.min(rows - 1, Math.floor(w / perRow));
      const arr = model.warpEvents[w];
      for (let k = 0; k < arr.length - 1; k++) {
        const i = arr[k], j = arr[k + 1];
        const t = ev.type[i];
        const st = t === EV.BARRIER_ARRIVE ? 3 : t === EV.GLOBAL_LOAD && j - i > 24 ? 2 : 1;
        const c0 = Math.floor(i * scale), c1 = Math.max(c0 + 1, Math.floor(j * scale));
        for (let c = c0; c < c1 && c < W; c++) acc[(r * W + c) * 4 + st] += 1;
      }
    }
    const img = new ImageData(W, rows);
    for (let px = 0; px < rows * W; px++) {
      let best = 0, total = 0;
      for (let s = 1; s < 4; s++) { total += acc[px * 4 + s]; if (acc[px * 4 + s] > acc[px * 4 + best]) best = s; }
      const c = total ? COLORS[best] : COLORS[0];
      const k = total ? 0.55 + 0.45 * Math.min(1, total / perRow) : 1;
      img.data[px * 4] = c[0] * k; img.data[px * 4 + 1] = c[1] * k; img.data[px * 4 + 2] = c[2] * k; img.data[px * 4 + 3] = 255;
    }
    const off = document.createElement("canvas");
    off.width = W; off.height = rows;
    off.getContext("2d")!.putImageData(img, 0, 0);
    return off;
  }, [model, rows]);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const cv = ref.current;
      if (!cv) return;
      const dpr = window.devicePixelRatio || 1;
      const w = cv.clientWidth, h = cv.clientHeight;
      if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
      const ctx = cv.getContext("2d")!;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(image, 0, 0, w, h);
      const { pos, selectedLine } = useStore.getState();
      const n = model.ev.n;
      for (const f of model.header.derived.findings) {
        if (f.worst_seq == null) continue;
        const x = (f.worst_seq / n) * w;
        ctx.fillStyle = f.line === selectedLine ? "#ff3b5c" : "rgba(255,59,92,0.7)";
        ctx.beginPath(); ctx.moveTo(x - 5, 0); ctx.lineTo(x + 5, 0); ctx.lineTo(x, 7); ctx.fill();
      }
      const x = (pos / n) * w;
      ctx.fillStyle = "rgba(255,255,255,0.12)";
      ctx.fillRect(0, 0, x, h);
      ctx.fillStyle = "#fff";
      ctx.shadowColor = "#22d3ee"; ctx.shadowBlur = 12;
      ctx.fillRect(x - 1, 0, 2, h);
      ctx.shadowBlur = 0;
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [image, model]);

  const seekAt = (e: React.PointerEvent) => {
    const r = ref.current.getBoundingClientRect();
    useStore.getState().seek(((e.clientX - r.left) / r.width) * model.ev.n);
  };

  return (
    <div className="timeline">
      <div className="timeline-legend">
        <span><i style={{ background: "#22d3ee" }} />issuing</span>
        <span><i style={{ background: "#fbbf24" }} />waiting on memory</span>
        <span><i style={{ background: "#c084fc" }} />waiting at barrier</span>
        <span><i style={{ background: "#ff3b5c" }} />finding</span>
        <span className="muted">{model.nWarps.toLocaleString()} warps · {model.ev.n.toLocaleString()} events · x = event order</span>
      </div>
      <canvas
        ref={ref}
        onPointerDown={(e) => { (e.target as Element).setPointerCapture(e.pointerId); seekAt(e); }}
        onPointerMove={(e) => e.buttons && seekAt(e)}
      />
    </div>
  );
}
