import { useStore } from "../store";
import { EV_NAMES } from "../trace/types";
import { upperBound, type Model } from "../trace/model";
import { bankStacks, lastSharedOn } from "../three/Banks3D";
import { usePos } from "./usePos";

/** The classic 32-bank view for the most recent shared-memory access. */
export function BankGrid({ model }: { model: Model }) {
  const p = usePos();
  const sm = useStore((s) => s.selectedSM);
  const i = sm !== null ? lastSharedOn(model, sm, p) : (() => {
    const k = upperBound(model.sharedIdx, p) - 1;
    return k >= 0 ? model.sharedIdx[k] : -1;
  })();
  if (model.sharedIdx.length === 0)
    return <div className="empty">This kernel never touches shared memory.</div>;
  if (i < 0) return <div className="empty">No shared-memory access yet. Press play.</div>;
  const ev = model.ev;
  const stacks = bankStacks(model, i);
  const degree = Math.max(...stacks);
  const ins = model.header.instrs[ev.instr[i]];
  const H = Math.max(4, degree);
  return (
    <div className="bankgrid">
      <div className="kv">
        <b className={degree > 1 ? "bad" : "good"}>{degree > 1 ? `${degree}-way conflict` : "conflict-free"}</b>
        <span>{EV_NAMES[ev.type[i]]} · warp {ev.warp[i]} · SM {ev.sm[i]} · line {ins.line}</span>
      </div>
      <code className="sass">{ins.sass}</code>
      <div className="banks" style={{ gridTemplateRows: `repeat(${H}, 1fr)` }}>
        {stacks.map((h, b) =>
          Array.from({ length: H }, (_, k) => (
            <div
              key={`${b}-${k}`}
              className={`cell ${k < h ? (h > 1 ? "hot" : "ok") : ""}`}
              style={{ gridColumn: b + 1, gridRow: H - k }}
            />
          )),
        )}
      </div>
      <div className="bank-axis"><span>bank 0</span><span>16</span><span>31</span></div>
      <p className="hint">
        Each column is one of 32 shared-memory banks. Each block is a distinct 4-byte word that bank must serve
        for this one warp instruction. A column taller than one is serialized: the warp waits {degree} passes.
        {sm === null && " Double-click an SM in 3D to pin this view to it."}
      </p>
    </div>
  );
}
