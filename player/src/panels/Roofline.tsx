import type { Model } from "../trace/model";

function point(m: Model) {
  const { bytes, flops, time_ms } = m.header.measurements;
  const ai = flops > 0 ? flops / bytes : 0;
  const gbps = bytes / (time_ms * 1e-3) / 1e9;
  const gflops = flops / (time_ms * 1e-3) / 1e9;
  return { ai, gbps, gflops };
}

/** Roofline: arithmetic intensity vs achieved throughput against the GPU's two ceilings. */
export function Roofline({ model, compare }: { model: Model; compare?: Model | null }) {
  const g = model.header.gpu;
  const W = 520, H = 300, pad = 46;
  const xmin = 0.01, xmax = 100, ymin = 0.1, ymax = g.peak_gflops * 3;
  const lx = (v: number) => pad + ((Math.log10(Math.max(v, xmin)) - Math.log10(xmin)) / (Math.log10(xmax) - Math.log10(xmin))) * (W - pad - 12);
  const ly = (v: number) => H - pad - ((Math.log10(Math.max(v, ymin)) - Math.log10(ymin)) / (Math.log10(ymax) - Math.log10(ymin))) * (H - pad - 12);
  const ridge = g.peak_gflops / g.peak_gbps;
  const roof = `M${lx(xmin)},${ly(xmin * g.peak_gbps)} L${lx(ridge)},${ly(g.peak_gflops)} L${lx(xmax)},${ly(g.peak_gflops)}`;
  const pts = [{ m: model, tone: "before" }, ...(compare ? [{ m: compare, tone: "after" }] : [])];
  return (
    <div className="roofline">
      <svg viewBox={`0 0 ${W} ${H}`}>
        {[0.01, 0.1, 1, 10, 100].map((v) => (
          <g key={v}>
            <line x1={lx(v)} x2={lx(v)} y1={12} y2={H - pad} className="grid" />
            <text x={lx(v)} y={H - pad + 16} className="tick">{v}</text>
          </g>
        ))}
        {[1, 10, 100, 1000, 10000].map((v) => (
          <g key={v}>
            <line x1={pad} x2={W - 12} y1={ly(v)} y2={ly(v)} className="grid" />
            <text x={pad - 6} y={ly(v) + 4} className="tick" textAnchor="end">{v >= 1000 ? `${v / 1000}k` : v}</text>
          </g>
        ))}
        <path d={roof} className="roof" />
        <text x={lx(0.03)} y={ly(0.03 * g.peak_gbps) - 10} className="roof-label" transform={`rotate(-22 ${lx(0.03)} ${ly(0.03 * g.peak_gbps) - 10})`}>
          {g.peak_gbps} GB/s
        </text>
        <text x={lx(ridge) + 8} y={ly(g.peak_gflops) - 8} className="roof-label">{(g.peak_gflops / 1000).toFixed(0)} TFLOP/s</text>
        {pts.map(({ m, tone }) => {
          const p = point(m);
          if (p.ai === 0) return null;
          return (
            <g key={tone}>
              <circle cx={lx(p.ai)} cy={ly(p.gflops)} r={7} className={`dot ${tone}`} />
              <text x={lx(p.ai) + 11} y={ly(p.gflops) + 4} className="dot-label">{m.header.kernel.name}</text>
            </g>
          );
        })}
        <text x={W / 2} y={H - 6} className="axis" textAnchor="middle">arithmetic intensity (FLOP / byte)</text>
        <text x={12} y={H / 2} className="axis" textAnchor="middle" transform={`rotate(-90 12 ${H / 2})`}>GFLOP/s</text>
      </svg>
      <div className="bw-bars">
        {pts.map(({ m, tone }) => {
          const p = point(m);
          const frac = Math.min(1, p.gbps / g.peak_gbps);
          return (
            <div key={tone} className="bw-row">
              <span className="bw-name">{m.header.kernel.name}</span>
              <div className="bw-track"><div className={`bw-fill ${tone}`} style={{ width: `${frac * 100}%` }} /></div>
              <span className="bw-val">{p.gbps.toFixed(0)} / {g.peak_gbps} GB/s</span>
            </div>
          );
        })}
      </div>
      <p className="hint">
        {model.header.measurements.modeled
          ? "Simulated trace: time is modeled by the warp simulator, not measured. Real captures take time from a separate uninstrumented run."
          : "Time comes from a separate uninstrumented run, never from the instrumented trace."}
        {point(model).ai === 0 && " This kernel does no math, so only its bandwidth bar is meaningful."}
      </p>
    </div>
  );
}
