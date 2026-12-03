import type { Model } from "../trace/model";
import { download } from "./record";

/** "Kernel Wrapped": an auto-made summary card, sized for social posts. */
export function drawWrapped(model: Model, before?: Model | null): HTMLCanvasElement {
  const W = 1200, H = 630;
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const c = cv.getContext("2d")!;
  const bg = c.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, "#04060d"); bg.addColorStop(0.6, "#0b1430"); bg.addColorStop(1, "#1b0b2e");
  c.fillStyle = bg; c.fillRect(0, 0, W, H);
  // die-like grid in the background
  for (let i = 0; i < 24; i++) {
    const x = 760 + (i % 6) * 70, y = 120 + Math.floor(i / 6) * 90 + (i >= 12 ? 40 : 0);
    const g = c.createRadialGradient(x + 28, y + 28, 2, x + 28, y + 28, 60);
    const hot = (i * 7) % 5 === 0;
    g.addColorStop(0, hot ? "rgba(244,114,182,0.55)" : "rgba(34,211,238,0.45)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    c.fillStyle = g; c.fillRect(x - 30, y - 30, 116, 116);
    c.strokeStyle = "rgba(148,163,184,0.25)"; c.lineWidth = 1.5;
    c.strokeRect(x, y, 56, 56);
  }
  const t = model.header.derived.totals;
  const font = (w: number, s: number, f = "Inter") => (c.font = `${w} ${s}px ${f}, system-ui, sans-serif`);
  c.fillStyle = "#22d3ee"; font(600, 22, "JetBrains Mono"); c.fillText("WARPSCOPE · KERNEL WRAPPED", 64, 84);
  c.fillStyle = "#f8fafc"; font(700, 56); c.fillText(model.header.kernel.name, 64, 160);
  c.fillStyle = "#94a3b8"; font(400, 22);
  c.fillText(`${model.header.kernel.grid.join("×")} blocks · ${model.header.kernel.block.join("×")} threads · ${model.header.gpu.name}`, 64, 198);
  const tiles: [string, string, string][] = [
    [`${Math.round(t.coalescing * 100)}%`, "coalesced", t.coalescing >= 0.8 ? "#a3e635" : "#f472b6"],
    [t.bank_conflict_events === 0 ? "0" : t.avg_conflict.toFixed(1) + "×", t.bank_conflict_events === 0 ? "bank conflicts" : "avg bank ways", t.bank_conflict_events === 0 ? "#a3e635" : "#ff3b5c"],
    [`${model.header.derived.findings.length}`, "findings", model.header.derived.findings.length ? "#fbbf24" : "#a3e635"],
  ];
  tiles.forEach(([v, l, col], k) => {
    const x = 64 + k * 220, y = 260;
    c.fillStyle = "rgba(15,23,42,0.75)"; roundRect(c, x, y, 200, 150, 18); c.fill();
    c.strokeStyle = "rgba(148,163,184,0.2)"; c.stroke();
    c.fillStyle = col; font(700, 58); c.fillText(v, x + 22, y + 82);
    c.fillStyle = "#cbd5e1"; font(500, 20); c.fillText(l, x + 22, y + 120);
  });
  if (before) {
    const sp = before.header.measurements.time_ms / model.header.measurements.time_ms;
    c.fillStyle = "#a3e635"; font(700, 40);
    c.fillText(`${sp.toFixed(2)}× faster than ${before.header.kernel.name}`, 64, 480);
  }
  c.fillStyle = "#64748b"; font(400, 18, "JetBrains Mono");
  c.fillText(model.header.source === "sim" ? "simulated trace · modeled timing" : "captured with NVBit on real hardware", 64, H - 60);
  return cv;
}

function roundRect(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  c.beginPath();
  c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
}

export function downloadWrapped(model: Model, before?: Model | null) {
  drawWrapped(model, before).toBlob((b) => b && download(b, `${model.header.kernel.name}-wrapped.png`));
}
