import { useStore } from "../store";
import type { Model } from "../trace/model";

const RULE_ICON: Record<string, string> = {
  bank_conflict: "▦", uncoalesced: "⋔", divergence: "⑂", barrier_imbalance: "⏸", occupancy: "◔", memory_bound: "⛁",
};

export function Diagnosis({ model, onFix, fixLabel }: { model: Model; onFix?: () => void; fixLabel?: string }) {
  const t = model.header.derived.totals;
  const fs = model.header.derived.findings;
  const sel = useStore((s) => s.selectedLine);
  const stat = (label: string, value: string, tone = "") => (
    <div className={`stat ${tone}`}><div className="stat-v">{value}</div><div className="stat-l">{label}</div></div>
  );
  return (
    <div className="diagnosis">
      <div className="stats">
        {stat("coalesced", `${Math.round(t.coalescing * 100)}%`, t.coalescing < 0.5 ? "bad" : t.coalescing < 0.8 ? "warn" : "good")}
        {stat("avg bank ways", t.avg_conflict.toFixed(1), t.avg_conflict > 1.5 ? "bad" : "good")}
        {stat("divergent branches", t.divergent_branches.toLocaleString(), t.divergent_branches > t.branches * 0.25 ? "warn" : "good")}
        {stat("run time", `${(model.header.measurements.time_ms * 1000).toFixed(2)} µs`)}
      </div>
      {fs.length === 0 ? (
        <div className="clean">
          <div className="clean-big">✓ Clean kernel</div>
          <p>No rule fired. Every shared access is conflict-free, global traffic is coalesced and warps stay converged.</p>
        </div>
      ) : (
        <>
          <div className="findings">
            {fs.map((f, k) => (
              <button
                key={k}
                className={`finding ${f.line !== null && f.line === sel ? "sel" : ""}`}
                onClick={() => {
                  const st = useStore.getState();
                  st.set({ selectedLine: f.line, panel: "diagnosis" });
                  if (f.worst_seq != null) st.seek(f.worst_seq);
                }}
              >
                <div className="f-head">
                  <span className="f-icon">{RULE_ICON[f.rule] ?? "•"}</span>
                  <span className="f-title">{f.title}</span>
                  <span className="f-where">{f.line ? `line ${f.line}` : "kernel"}</span>
                </div>
                <div className="sev"><div style={{ width: `${f.severity}%` }} /></div>
                <p className="f-ev">{f.evidence.split("`").map((s, i) => (i % 2 ? <code key={i}>{s}</code> : s))}</p>
                <p className="f-ex">{f.explanation}</p>
                <p className="f-fix"><b>Try:</b> {f.fix}</p>
              </button>
            ))}
          </div>
          {onFix && (
            <button className="fixit" onClick={onFix}>
              <span>⚡</span> {fixLabel ?? "Fix it"}
            </button>
          )}
        </>
      )}
    </div>
  );
}
