import { useEffect, useRef } from "react";
import { posFor, useStore } from "../store";
import { EV } from "../trace/types";
import { STATE, warpState, type Model } from "../trace/model";
import { bankStacks } from "../three/Banks3D";
import { KernelSynth } from "./synth";

/**
 * Drives the synth from the replay clock. A scheduler runs slightly ahead of
 * the picture; at high speed, the events of a frame are summarized into one
 * chord / one crackle so the audio stays musical instead of white noise.
 */
export function useKernelAudio(model: Model | null) {
  const synth = useRef<KernelSynth | null>(null);
  const muted = useStore((s) => s.muted);
  const volume = useStore((s) => s.volume);

  useEffect(() => {
    if (muted) { synth.current?.suspend(); return; }
    if (!synth.current) synth.current = new KernelSynth();
    synth.current.resume();
    synth.current.setVolume(volume);
  }, [muted, volume]);

  useEffect(() => {
    if (!model) return;
    let raf = 0;
    let last = Math.floor(posFor(model));
    let frame = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const st = useStore.getState();
      const s = synth.current;
      const p = Math.floor(posFor(model));
      if (!s || st.muted) { last = p; return; }
      if (p < last || p - last > 5000) { last = p; return; }
      const ev = model.ev;
      let worstShared = -1, worstDeg = 0, sharedSeen = 0, maxSeg = 0, globals = 0;
      for (let i = last + 1; i <= p; i++) {
        if (st.soloWarp !== null && ev.warp[i] !== st.soloWarp) continue;
        const t = ev.type[i];
        if (t === EV.SHARED_LOAD || t === EV.SHARED_STORE) {
          sharedSeen++;
          if (ev.degree[i] >= worstDeg) { worstDeg = ev.degree[i]; worstShared = i; }
        } else if (t === EV.GLOBAL_LOAD || t === EV.GLOBAL_STORE) {
          globals++;
          maxSeg = Math.max(maxSeg, ev.segments[i]);
        }
      }
      if (worstShared >= 0) {
        const stacks = bankStacks(model, worstShared);
        const used = stacks.map((h, b) => (h ? b : -1)).filter((b) => b >= 0);
        s.shared(used, worstDeg);
      }
      if (globals) s.global(maxSeg);
      if (frame++ % 6 === 0) {
        let live = 0, waiting = 0;
        const step = Math.max(1, Math.floor(model.nWarps / 256));
        for (let w = 0; w < model.nWarps; w += step) {
          const x = warpState(model, w, p);
          if (x === STATE.IDLE || x === STATE.DONE) continue;
          live++;
          if (x === STATE.BARRIER) waiting++;
        }
        s.barrier(live ? waiting / live : 0);
      }
      last = p;
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [model]);
}
