import { useEffect, useRef } from "react";
import { useStore } from "../store";
import type { Model } from "../trace/model";
import { usePos } from "./usePos";

const KW = /\b(__global__|__shared__|__syncthreads|__shfl_down_sync|void|int|unsigned|float|for|if|return|const|extern|#define)\b/g;

function highlight(line: string) {
  const parts: (string | JSX.Element)[] = [];
  const comment = line.indexOf("//");
  const code = comment >= 0 ? line.slice(0, comment) : line;
  let last = 0;
  code.replace(KW, (m, _g, idx: number) => {
    parts.push(code.slice(last, idx));
    parts.push(<span key={idx} className="kw">{m}</span>);
    last = idx + m.length;
    return m;
  });
  parts.push(code.slice(last));
  if (comment >= 0) parts.push(<span key="c" className="cm">{line.slice(comment)}</span>);
  return parts;
}

function chip(label: string, value: string, tone: string) {
  return <span className={`chip ${tone}`} key={label}>{label} {value}</span>;
}

/** CUDA source annotated per line; click a line to light up its events and jump to its worst moment. */
export function Source({ model }: { model: Model }) {
  const p = usePos();
  const sel = useStore((s) => s.selectedLine);
  const lines = model.header.kernel.source.split("\n");
  const stats = model.header.derived.lines;
  const nowLine = model.lineOf[model.ev.instr[Math.min(p, model.ev.n - 1)]];
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    box.current?.querySelector(".src-line.sel")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [sel]);
  return (
    <div className="source" ref={box}>
      <div className="src-file">{model.header.kernel.file}</div>
      {lines.map((text, k) => {
        const ln = k + 1;
        const s = stats[String(ln)];
        const chips = [];
        if (s) {
          chips.push(chip("×", s.executions.toLocaleString(), "dim"));
          if (s.avg_conflict != null) chips.push(chip("bank", `${s.avg_conflict.toFixed(1)}-way`, s.avg_conflict > 1.5 ? "bad" : "good"));
          if (s.coalescing != null) chips.push(chip("coal", `${Math.round(s.coalescing * 100)}%`, s.coalescing < 0.5 ? "bad" : s.coalescing < 0.8 ? "warn" : "good"));
          if (s.divergence != null) chips.push(chip("div", `${Math.round(s.divergence * 100)}%`, s.divergence > 0.25 ? "warn" : "good"));
        }
        return (
          <div
            key={ln}
            className={`src-line ${s ? "hit" : ""} ${sel === ln ? "sel" : ""} ${nowLine === ln ? "now" : ""}`}
            onClick={() => {
              const st = useStore.getState();
              if (st.selectedLine === ln) return st.set({ selectedLine: null });
              st.set({ selectedLine: ln });
              if (s?.worst_seq != null) st.seek(s.worst_seq);
            }}
          >
            <span className="ln">{ln}</span>
            <span className="code">{highlight(text)}</span>
            <span className="chips">{chips}</span>
          </div>
        );
      })}
    </div>
  );
}
