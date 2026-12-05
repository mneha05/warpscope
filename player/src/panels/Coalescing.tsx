import { useStore } from "../store";
import { EV_NAMES } from "../trace/types";
import { popcount, upperBound, type Model } from "../trace/model";
import { usePos } from "./usePos";

/** 32 lane addresses mapped onto 128-byte memory segments for the latest global access. */
export function Coalescing({ model }: { model: Model }) {
  const p = usePos();
  const sm = useStore((s) => s.selectedSM);
  const gi = model.globalIdx;
  let i = -1;
  for (let k = upperBound(gi, p) - 1, g = 0; k >= 0 && g < 5000; k--, g++)
    if (sm === null || model.ev.sm[gi[k]] === sm) { i = gi[k]; break; }
  if (gi.length === 0) return <div className="empty">No global memory traffic in this kernel.</div>;
  if (i < 0) return <div className="empty">No global access yet. Press play.</div>;
  const ev = model.ev;
  const mask = ev.mask[i];
  const addrs: (number | null)[] = [];
  for (let l = 0; l < 32; l++) addrs.push((mask >>> l) & 1 ? ev.base[i] + ev.offsets[i * 32 + l] : null);
  const segs = [...new Set(addrs.filter((a) => a !== null).map((a) => Math.floor(a! / 128)))].sort((a, b) => a - b);
  const sectors = ev.sectors[i];
  const eff = sectors ? (popcount(mask) * 4) / (sectors * 32) : 1;
  const W = 600, laneW = W / 32, segW = Math.min(90, (W - 10) / segs.length);
  const segX = (s: number) => (W - segs.length * segW) / 2 + segs.indexOf(s) * segW + segW / 2;
  const ins = model.header.instrs[ev.instr[i]];
  return (
    <div className="coalescing">
      <div className="kv">
        <b className={eff >= 0.8 ? "good" : eff >= 0.5 ? "warn" : "bad"}>{Math.round(eff * 100)}% efficient</b>
        <span>{EV_NAMES[ev.type[i]]} · {segs.length} segment{segs.length > 1 ? "s" : ""} · {sectors} sectors · line {ins.line}</span>
      </div>
      <svg viewBox={`0 0 ${W} 190`} className="coal-svg">
        {addrs.map((a, l) => {
          const x = l * laneW + laneW / 2;
          if (a === null) return <circle key={l} cx={x} cy={16} r={5} className="lane-off" />;
          const sx = segX(Math.floor(a / 128));
          return (
            <g key={l}>
              <path d={`M${x},22 C${x},90 ${sx},90 ${sx},150`} className={segs.length > 2 ? "wire bad" : "wire"} />
              <circle cx={x} cy={16} r={5} className="lane-on" />
            </g>
          );
        })}
        {segs.map((s) => (
          <g key={s}>
            <rect x={segX(s) - segW / 2 + 2} y={150} width={segW - 4} height={26} rx={4} className="seg" />
            {segW > 40 && <text x={segX(s)} y={167} className="seg-label">0x{(s * 128).toString(16).slice(-5)}</text>}
          </g>
        ))}
        <text x={2} y={8} className="axis-label">lanes 0..31</text>
        <text x={2} y={188} className="axis-label">128-byte segments</text>
      </svg>
      <p className="hint">
        Top: the 32 lanes of one warp. Bottom: every 128-byte memory segment the access touches. One tight bundle
        is a coalesced access; a fan of wires means DRAM moves {segs.length}× more lines than the data needs.
      </p>
    </div>
  );
}
