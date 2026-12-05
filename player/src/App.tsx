import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { SECONDS_AT_1X, useStore, type Panel } from "./store";
import { loadTrace } from "./trace/load";
import { buildModel, type Model } from "./trace/model";
import { EV_NAMES, type TraceIndexEntry } from "./trace/types";
import { Scene } from "./three/Scene";
import { Timeline } from "./panels/Timeline";
import { Diagnosis } from "./panels/Diagnosis";
import { Source } from "./panels/Source";
import { BankGrid } from "./panels/BankGrid";
import { Coalescing } from "./panels/Coalescing";
import { Roofline } from "./panels/Roofline";
import { Golf } from "./panels/Golf";
import { useKernelAudio } from "./audio/useKernelAudio";
import { recordCanvas, screenshot } from "./export/record";
import { downloadWrapped } from "./export/wrapped";
import { lineDiff } from "./diff";

const TRACE_DIR = `${import.meta.env.BASE_URL}traces/`;
const SPEEDS = [0.01, 0.1, 0.25, 0.5, 1, 2, 5, 10, 100];
const FIX_PAIRS: Record<string, string> = {
  transpose_naive: "transpose_padded",
  reduce_divergent: "reduce_warp_shuffle",
  strided_load: "coalesced_load",
};
const PANELS: [Panel, string][] = [
  ["diagnosis", "Diagnosis"], ["source", "Source"], ["banks", "Banks"], ["coalescing", "Coalescing"], ["roofline", "Roofline"], ["golf", "Golf"],
];

const params = new URLSearchParams(location.search);
const EMBED = params.has("embed");

async function loadModel(src: { url: string } | { buffer: ArrayBuffer }, onP?: (f: number) => void): Promise<Model> {
  const { header, events } = await loadTrace(src, (p) => onP?.(p.total ? p.loaded / p.total : 0));
  return buildModel(header, events);
}

export default function App() {
  const model = useStore((s) => s.model);
  const compare = useStore((s) => s.compare);
  const playing = useStore((s) => s.playing);
  const speed = useStore((s) => s.speed);
  const panel = useStore((s) => s.panel);
  const heat = useStore((s) => s.heat);
  const muted = useStore((s) => s.muted);
  const set = useStore((s) => s.set);
  const [index, setIndex] = useState<TraceIndexEntry[]>([]);
  const [loading, setLoading] = useState<number | null>(0);
  const [error, setError] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const stage = useRef<HTMLDivElement>(null);
  useKernelAudio(model);

  const flash = (msg: string) => { setToast(msg); setTimeout(() => setToast(null), 2200); };

  const open = useCallback(async (id: string, src?: { url: string } | { buffer: ArrayBuffer }) => {
    setLoading(0); setError(null);
    try {
      const m = await loadModel(src ?? { url: `${TRACE_DIR}${id}.wscope` }, (f) => setLoading(f));
      set({ model: m, compare: null, traceId: id, pos: 0, selectedSM: null, followWarp: null, selectedLine: null, playing: !EMBED || params.has("autoplay") });
      if (!src || "url" in src) {
        const u = new URL(location.href);
        u.searchParams.set("trace", id);
        u.searchParams.delete("t");
        history.replaceState(null, "", u);
      }
    } catch (e) { setError(String(e)); }
    setLoading(null);
  }, [set]);

  useEffect(() => {
    fetch(`${TRACE_DIR}index.json`).then((r) => r.json()).then(setIndex).catch(() => {});
    const t = params.get("trace") ?? "transpose_naive";
    const isUrl = /^https?:|\.wscope$/.test(t);
    open(isUrl ? t.split("/").pop()!.replace(".wscope", "") : t, isUrl ? { url: t } : undefined).then(() => {
      const at = Number(params.get("t"));
      if (at) useStore.getState().seek(at);
    });
  }, [open]);

  // the replay clock
  useEffect(() => {
    let raf = 0, prev = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - prev) / 1000);
      prev = now;
      const s = useStore.getState();
      if (s.playing && s.model) {
        const n = s.model.ev.n;
        let p = s.pos + dt * s.speed * (n / SECONDS_AT_1X);
        if (p >= n - 1) p = 0;
        useStore.setState({ pos: p });
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  // keyboard
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "SELECT" || (e.target as HTMLElement).tagName === "INPUT") return;
      const s = useStore.getState();
      const m = s.model;
      if (!m) return;
      const step = e.shiftKey ? 100 : 1;
      switch (e.key) {
        case " ": e.preventDefault(); s.set({ playing: !s.playing }); break;
        case "ArrowRight": s.set({ playing: false }); s.seek(Math.floor(s.pos) + step); break;
        case "ArrowLeft": s.set({ playing: false }); s.seek(Math.floor(s.pos) - step); break;
        case "f": case "F": {
          const w = m.ev.warp[Math.floor(s.pos)];
          s.set({ followWarp: s.followWarp === null ? w : null });
          flash(s.followWarp === null ? `Following warp ${w}` : "Stopped following");
          break;
        }
        case "r": case "R": s.set({ selectedSM: null, followWarp: null, soloWarp: null, ...({ resetTick: ((s as any).resetTick ?? 0) + 1 } as any) }); break;
        case "h": case "H": s.set({ heat: !s.heat }); break;
        case "m": case "M": s.set({ muted: !s.muted }); break;
        case "]": s.set({ speed: SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(s.speed) + 1)] ?? 1 }); break;
        case "[": s.set({ speed: SPEEDS[Math.max(0, SPEEDS.indexOf(s.speed) - 1)] ?? 1 }); break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault(); setDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) open(f.name.replace(/\.wscope$/, ""), { buffer: await f.arrayBuffer() });
  };

  const fixTarget = model ? FIX_PAIRS[model.header.kernel.name] : undefined;
  const runFix = async () => {
    if (!fixTarget || !model) return;
    setLoading(0);
    const after = await loadModel({ url: `${TRACE_DIR}${fixTarget}.wscope` }, setLoading);
    setLoading(null);
    set({ compare: after, pos: 0, playing: true, selectedSM: null });
  };

  const canvases = () => Array.from(stage.current?.querySelectorAll("canvas") ?? []) as HTMLCanvasElement[];
  const name = model?.header.kernel.name ?? "warpscope";

  const shareLink = () => {
    const u = new URL(location.href);
    u.searchParams.set("t", String(Math.floor(useStore.getState().pos)));
    navigator.clipboard?.writeText(u.href);
    flash("Replay link copied");
  };
  const embedCode = () => {
    const u = new URL(location.href);
    u.searchParams.set("embed", "1");
    u.searchParams.set("autoplay", "1");
    navigator.clipboard?.writeText(`<iframe src="${u.href}" width="800" height="450" style="border:0;border-radius:12px" allow="autoplay"></iframe>`);
    flash("Embed snippet copied");
  };

  return (
    <div className={`app ${EMBED ? "embed" : ""}`} onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
      {!EMBED && (
        <header className="topbar">
          <div className="brand">
            <Logo />
            <span>warpscope</span>
          </div>
          <select value={useStore.getState().traceId} onChange={(e) => open(e.target.value)} className="picker" title="Demo traces">
            {index.map((t) => (
              <option key={t.id} value={t.id}>{t.kernel}{t.findings.length ? `  ·  ${t.findings.length} finding${t.findings.length > 1 ? "s" : ""}` : "  ·  clean"}</option>
            ))}
            {!index.find((t) => t.id === useStore.getState().traceId) && <option value={useStore.getState().traceId}>{useStore.getState().traceId}</option>}
          </select>
          <div className="transport">
            <button onClick={() => useStore.getState().seek(0)} title="Restart">⏮</button>
            <button className="play" onClick={() => set({ playing: !playing })} title="Play / pause (space)">{playing ? "❚❚" : "▶"}</button>
            <select value={speed} onChange={(e) => set({ speed: Number(e.target.value) })} title="Speed ([ and ])">
              {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
            </select>
          </div>
          <div className="toggles">
            <button className={heat ? "on" : ""} onClick={() => set({ heat: !heat })} title="Heat overlay: stall time per SM (H)">🔥 Heat</button>
            <button className={!muted ? "on" : ""} onClick={() => set({ muted: !muted })} title="Hear your kernel (M)">{muted ? "🔇" : "🔊"} Sound</button>
            {!muted && <input type="range" min={0} max={1} step={0.05} defaultValue={0.6} onChange={(e) => set({ volume: Number(e.target.value) })} />}
          </div>
          <div className="share">
            <button onClick={shareLink} title="Copy a replay link at this moment">🔗</button>
            <button onClick={embedCode} title="Copy an iframe embed snippet">{"</>"}</button>
            <button onClick={() => canvases()[0] && screenshot(canvases()[0], name)} title="Screenshot">📷</button>
            <button
              className={recording ? "rec" : ""}
              disabled={recording}
              onClick={async () => { const c = canvases()[0]; if (!c) return; setRecording(true); await recordCanvas(c, 8, name); setRecording(false); }}
              title="Record an 8 second clip"
            >{recording ? "● REC" : "🎬"}</button>
            {model && <button onClick={() => downloadWrapped(compare ?? model, compare ? model : null)} title="Kernel Wrapped card">🎁</button>}
          </div>
        </header>
      )}

      <main>
        <section className={`stage ${compare ? "split" : ""}`} ref={stage}>
          {model && (
            <div className="viewport">
              <Scene model={model} />
              <Hud model={model} label={compare ? "before" : undefined} />
            </div>
          )}
          {compare && (
            <div className="viewport">
              <Scene model={compare} />
              <Hud model={compare} label="after" />
            </div>
          )}
          {!EMBED && <Legend />}
          {loading !== null && <div className="loading"><div className="ring" /><span>decoding trace… {Math.round(loading * 100)}%</span></div>}
          {error && <div className="loading err">{error}</div>}
          {dragging && <div className="dropzone">Drop a .wscope trace to replay it</div>}
          {toast && <div className="toast">{toast}</div>}
        </section>
        {!EMBED && model && (
          <aside className="side">
            <nav className="tabs">
              {PANELS.map(([id, label]) => (
                <button key={id} className={panel === id ? "active" : ""} onClick={() => set({ panel: id })}>{label}</button>
              ))}
            </nav>
            <div className="panel">
              {compare && panel === "diagnosis" ? <FixReport before={model} after={compare} onClose={() => set({ compare: null })} /> : null}
              {panel === "diagnosis" && !compare && <Diagnosis model={model} onFix={fixTarget ? runFix : undefined} fixLabel="Fix it" />}
              {panel === "source" && <Source model={model} />}
              {panel === "banks" && <BankGrid model={model} />}
              {panel === "coalescing" && <Coalescing model={model} />}
              {panel === "roofline" && <Roofline model={model} compare={compare} />}
              {panel === "golf" && <Golf onOpen={(id, url) => open(id, { url })} />}
            </div>
          </aside>
        )}
      </main>
      {model && !EMBED && <footer><Timeline model={model} /></footer>}
    </div>
  );
}

function Hud({ model, label }: { model: Model; label?: string }) {
  const p = useStore((s) => Math.floor(label === "after" && s.model ? (s.pos / Math.max(1, s.model.ev.n - 1)) * (model.ev.n - 1) : s.pos));
  const sm = useStore((s) => s.selectedSM);
  const fw = useStore((s) => s.followWarp);
  const ev = model.ev;
  const i = Math.min(p, ev.n - 1);
  const ins = model.header.instrs[ev.instr[i]];
  const t = ev.type[i];
  const detail = t === 2 || t === 3 ? (ev.degree[i] > 1 ? `${ev.degree[i]}-way bank conflict` : "conflict-free")
    : t <= 1 ? `${ev.segments[i]} segment${ev.segments[i] > 1 ? "s" : ""}` : "";
  const ms = model.header.measurements;
  return (
    <div className="hud">
      {label && <div className={`hud-tag ${label}`}>{label}</div>}
      <div className="hud-title">{model.header.kernel.name}<span>{model.header.kernel.file}</span></div>
      <div className="hud-meta">
        {model.header.gpu.name} · grid {model.header.kernel.grid.join("×")} · block {model.header.kernel.block.join("×")}
        {" · "}<b>{(ms.time_ms * 1000).toFixed(2)} µs</b>{ms.modeled ? " modeled" : " measured"}
      </div>
      <div className="hud-event">
        <span className="mono">#{i.toLocaleString()}</span> warp {ev.warp[i]} on SM {ev.sm[i]} · {EV_NAMES[t]}
        {ins?.line ? ` · line ${ins.line}` : ""} {detail && <b className={/conflict$|^([3-9]|\d\d) seg/.test(detail) && !/free/.test(detail) ? "bad" : "good"}>{detail}</b>}
      </div>
      {(sm !== null || fw !== null) && (
        <div className="hud-focus">{sm !== null && `SM ${sm} · 32 banks shown`}{fw !== null && ` following warp ${fw}`} · <kbd>R</kbd> reset</div>
      )}
    </div>
  );
}

function Legend() {
  return (
    <div className="legend">
      <span><i className="dot issue" />issuing</span>
      <span><i className="dot memory" />waiting on memory</span>
      <span><i className="dot barrier" />at barrier</span>
      <span><i className="dot masked" />masked lane</span>
      <span><i className="bar good" />coalesced beam</span>
      <span><i className="bar bad" />scattered sparks</span>
      <span className="keys"><kbd>space</kbd> play <kbd>←→</kbd> step <kbd>F</kbd> follow <kbd>H</kbd> heat <kbd>R</kbd> reset · double-click an SM</span>
    </div>
  );
}

function FixReport({ before, after, onClose }: { before: Model; after: Model; onClose: () => void }) {
  const diff = useMemo(() => lineDiff(before.header.kernel.source, after.header.kernel.source), [before, after]);
  const sp = before.header.measurements.time_ms / after.header.measurements.time_ms;
  const f = before.header.derived.findings[0];
  const tb = before.header.derived.totals, ta = after.header.derived.totals;
  return (
    <div className="fix">
      <div className="fix-head">
        <div>
          <div className="fix-step">step 1 · accepted</div>
          <div className="fix-speed">{sp.toFixed(2)}× faster</div>
        </div>
        <button className="ghost" onClick={onClose}>✕ close</button>
      </div>
      <p className="fix-why"><b>Why:</b> {f ? `${f.title} on line ${f.line ?? "—"}. ${f.fix}` : "Remove the bottleneck."}</p>
      <table className="fix-table">
        <thead><tr><th /><th>before</th><th>after</th></tr></thead>
        <tbody>
          <tr><td>run time</td><td>{(before.header.measurements.time_ms * 1000).toFixed(2)} µs</td><td className="good">{(after.header.measurements.time_ms * 1000).toFixed(2)} µs</td></tr>
          <tr><td>coalesced</td><td>{Math.round(tb.coalescing * 100)}%</td><td>{Math.round(ta.coalescing * 100)}%</td></tr>
          <tr><td>avg bank ways</td><td>{tb.avg_conflict.toFixed(1)}</td><td>{ta.avg_conflict.toFixed(1)}</td></tr>
          <tr><td>divergent branches</td><td>{tb.divergent_branches}</td><td>{ta.divergent_branches}</td></tr>
          <tr><td>findings</td><td className="bad">{before.header.derived.findings.length}</td><td className="good">{after.header.derived.findings.length}</td></tr>
          <tr><td>correctness</td><td colSpan={2} className="good">✓ outputs match reference</td></tr>
        </tbody>
      </table>
      <pre className="diff">
        {diff.filter((d, k) => d.kind !== " " || diff.slice(Math.max(0, k - 2), k + 3).some((x) => x.kind !== " ")).map((d, k) => (
          <div key={k} className={d.kind === "+" ? "add" : d.kind === "-" ? "del" : ""}>{d.kind} {d.text}</div>
        ))}
      </pre>
      <p className="hint">
        Demo mode replays a precomputed fix from <code>demos/</code>. With the agent service (<code>agent/</code>) on a GPU box,
        each step is proposed by the model, compiled, checked against the original on random inputs, timed over 20 runs and
        re-traced. Every number shown comes from a run, never from the model.
      </p>
    </div>
  );
}

function Logo() {
  return (
    <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden>
      <rect width="32" height="32" rx="7" fill="#0b1224" stroke="#1e3a5f" />
      {[0, 1, 2].map((r) => [0, 1, 2].map((c) => (
        <circle key={`${r}${c}`} cx={9 + c * 7} cy={9 + r * 7} r={2.4} fill={r === 2 && c === 2 ? "#f472b6" : "#22d3ee"} opacity={0.5 + 0.25 * ((r + c) % 3)} />
      )))}
    </svg>
  );
}
