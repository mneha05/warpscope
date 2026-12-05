import { useEffect, useState } from "react";

const API = (import.meta.env.VITE_GOLF_API as string | undefined)?.replace(/\/$/, "");

interface Challenge { id: string; title: string; blurb: string; signature: string; grid: number[]; block: number[] }
interface Entry {
  id: number; rank: number; name: string; time_ms: number;
  spread_ms: [number, number] | null; speedup: number | null; trace: string | null;
}

// mirrors golf/challenges.toml, so the course is browsable with no server
const COURSE: Challenge[] = [
  { id: "transpose", title: "Matrix transpose", blurb: "4096 x 4096 floats. Coalesce both the read and the write.", signature: "transpose(float* out, const float* in, int n)", grid: [128, 128, 1], block: [32, 8, 1] },
  { id: "reduce", title: "Parallel reduction", blurb: "Sum 2^24 floats into out[0]. Bandwidth is the ceiling.", signature: "reduce(const float* in, float* out, int n)", grid: [256, 1, 1], block: [256, 1, 1] },
  { id: "softmax", title: "Row softmax", blurb: "4096 rows x 1024 cols, numerically stable.", signature: "softmax(const float* in, float* out, int rows, int cols)", grid: [4096, 1, 1], block: [256, 1, 1] },
  { id: "histogram", title: "Histogram", blurb: "256 bins over the low byte of 2^24 ints. Atomics fight back.", signature: "histogram(const int* in, unsigned* hist, int n)", grid: [512, 1, 1], block: [256, 1, 1] },
  { id: "matmul", title: "Tiled matmul", blurb: "C = A * B, 1024 x 1024 fp32. Climb the roofline.", signature: "matmul(const float* A, const float* B, float* C, int n)", grid: [64, 64, 1], block: [16, 16, 1] },
];

const us = (ms: number) => `${(ms * 1000).toFixed(1)} µs`;

export function Golf({ onOpen }: { onOpen: (id: string, url: string) => void }) {
  const [course, setCourse] = useState<Challenge[]>(COURSE);
  const [pick, setPick] = useState("transpose");
  const [board, setBoard] = useState<Entry[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!API) return;
    fetch(`${API}/golf/challenges`).then((r) => r.json()).then(setCourse).catch(() => {});
  }, []);

  useEffect(() => {
    if (!API) return;
    setBoard(null); setErr(null);
    fetch(`${API}/golf/${pick}/leaderboard`)
      .then((r) => (r.ok ? r.json() : Promise.reject(r.statusText)))
      .then(setBoard)
      .catch((e) => setErr(`Golf server unreachable: ${e}`));
  }, [pick]);

  const ch = course.find((c) => c.id === pick) ?? course[0];

  return (
    <div className="golf">
      <div className="golf-course">
        {course.map((c) => (
          <button key={c.id} className={c.id === pick ? "on" : ""} onClick={() => setPick(c.id)}>{c.id}</button>
        ))}
      </div>
      <h3>⛳ {ch.title}</h3>
      <p className="golf-blurb">{ch.blurb}</p>
      <code className="golf-sig">__global__ void {ch.signature.replace(/^__global__ void /, "")}</code>
      <div className="golf-launch">grid {ch.grid.join("×")} · block {ch.block.join("×")} · override with <code>// @launch</code></div>

      {API ? (
        <>
          {err && <p className="bad">{err}</p>}
          {board && board.length === 0 && <p className="hint">No verified runs yet. Be the first on the board.</p>}
          {board && board.length > 0 && (
            <table className="golf-board">
              <thead><tr><th>#</th><th>player</th><th>median</th><th>vs ref</th><th /></tr></thead>
              <tbody>
                {board.map((e) => (
                  <tr key={e.id} className={e.rank <= 3 ? `podium p${e.rank}` : ""}>
                    <td>{e.rank}</td>
                    <td>{e.name}</td>
                    <td className="mono" title={e.spread_ms ? `spread ${us(e.spread_ms[0])} – ${us(e.spread_ms[1])}` : ""}>{us(e.time_ms)}</td>
                    <td className="good">{e.speedup ? `${e.speedup.toFixed(2)}×` : "—"}</td>
                    <td>{e.trace
                      ? <button className="ghost" onClick={() => onOpen(`golf-${pick}-${e.id}`, `${API}/golf/entries/${e.id}/trace`)} title="Watch why it is fast">▶ replay</button>
                      : <span className="hint">no trace</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      ) : (
        <div className="golf-offline">
          <p>No live board connected. Host one on any GPU box:</p>
          <pre>{`uvicorn api:app --app-dir golf --port 8001\nVITE_GOLF_API=http://gpu-box:8001 npm run build`}</pre>
          <p className="hint">Submissions are verified on seeded inputs, timed over 20 uninstrumented runs and traced under NVBit,
            so every row links to a replay that shows why it is fast.</p>
        </div>
      )}
    </div>
  );
}
