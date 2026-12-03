import { useMemo } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { posFor, useStore } from "../store";
import { EV } from "../trace/types";
import { upperBound, type Model } from "../trace/model";
import { channelOf, type Layout } from "./layout";
import { C } from "./palette";

const AGE = 90; // events a beam stays lit
const MAX_LINES = 6000;
const MAX_PULSES = 3000;

/**
 * Global memory traffic as light. A coalesced warp access is one tight bright
 * beam into one segment; a scattered one explodes into many thin sparks.
 */
export function Beams({ model, layout }: { model: Model; layout: Layout }) {
  const lines = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_LINES * 6), 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(MAX_LINES * 6), 3));
    return g;
  }, []);
  const pulses = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_PULSES * 3), 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(MAX_PULSES * 3), 3));
    return g;
  }, []);
  const lineMat = useMemo(() => new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false,
  }), []);
  const pulseMat = useMemo(() => new THREE.PointsMaterial({
    size: 0.35, vertexColors: true, transparent: true, blending: THREE.AdditiveBlending,
    depthWrite: false, sizeAttenuation: true, toneMapped: false,
  }), []);
  const col = useMemo(() => new THREE.Color(), []);
  const segs = useMemo(() => new Set<number>(), []);

  useFrame(() => {
    const { soloWarp } = useStore.getState();
    const pos = posFor(model);
    const ev = model.ev;
    const p = Math.floor(pos);
    const frac = pos - p;
    const LP = lines.attributes.position.array as Float32Array;
    const LC = lines.attributes.color.array as Float32Array;
    const PP = pulses.attributes.position.array as Float32Array;
    const PC = pulses.attributes.color.array as Float32Array;
    let nl = 0, np = 0;
    const gi = model.globalIdx;
    const hi = upperBound(gi, p);
    for (let k = hi - 1; k >= 0; k--) {
      const i = gi[k];
      const age = (p - i + frac) / AGE;
      if (age > 1) break;
      if (soloWarp !== null && ev.warp[i] !== soloWarp) continue;
      const s = layout.sm[ev.sm[i]];
      segs.clear();
      const mask = ev.mask[i];
      for (let l = 0; l < 32; l++)
        if ((mask >>> l) & 1) segs.add(Math.floor((ev.base[i] + ev.offsets[i * 32 + l]) / 128));
      const scattered = segs.size > 2;
      const isLoad = ev.type[i] === EV.GLOBAL_LOAD;
      const fade = (1 - age) * (1 - age);
      const intensity = scattered ? 0.9 / Math.sqrt(segs.size) : 2.4;
      col.copy(!isLoad ? C.store : scattered ? C.beamBad : C.beamGood).multiplyScalar(intensity * fade);
      for (const seg of segs) {
        const d = layout.dram[channelOf(seg)];
        const jitter = scattered ? ((seg * 2654435761) % 1000) / 1000 - 0.5 : 0;
        const x0 = s.x, y0 = 0.9, z0 = s.z;
        const x1 = d.x - d.side * 0.7, y1 = 0.35, z1 = d.z + jitter * 1.6;
        const copies = scattered ? 1 : 3;
        for (let c = 0; c < copies && nl < MAX_LINES; c++) {
          const off = (c - (copies - 1) / 2) * 0.05;
          LP.set([x0, y0 + off, z0 + off, x1, y1 + off, z1 + off], nl * 6);
          LC.set([col.r, col.g, col.b, col.r * 0.4, col.g * 0.4, col.b * 0.4], nl * 6);
          nl++;
        }
        if (np < MAX_PULSES) {
          const f = isLoad ? 1 - Math.min(1, age * 2.2) : Math.min(1, age * 2.2);
          PP.set([x0 + (x1 - x0) * (1 - f), y0 + (y1 - y0) * (1 - f) + Math.sin(f * Math.PI) * 0.8, z0 + (z1 - z0) * (1 - f)], np * 3);
          PC.set([col.r * 1.5, col.g * 1.5, col.b * 1.5], np * 3);
          np++;
        }
      }
      if (nl >= MAX_LINES) break;
    }
    lines.setDrawRange(0, nl * 2);
    pulses.setDrawRange(0, np);
    lines.attributes.position.needsUpdate = true;
    lines.attributes.color.needsUpdate = true;
    pulses.attributes.position.needsUpdate = true;
    pulses.attributes.color.needsUpdate = true;
  });

  return (
    <group>
      <lineSegments geometry={lines} material={lineMat} frustumCulled={false} />
      <points geometry={pulses} material={pulseMat} frustumCulled={false} />
    </group>
  );
}
