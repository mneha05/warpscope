import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { posFor, useStore } from "../store";
import { upperBound, type Model } from "../trace/model";
import { TILE, type Layout } from "./layout";
import { C } from "./palette";

/** Bank state of a shared access: distinct words queued per bank. */
export function bankStacks(model: Model, i: number): number[] {
  const ev = model.ev;
  const words: Set<number>[] = Array.from({ length: 32 }, () => new Set());
  const mask = ev.mask[i];
  for (let l = 0; l < 32; l++) {
    if (!((mask >>> l) & 1)) continue;
    const w = Math.floor((ev.base[i] + ev.offsets[i * 32 + l]) / 4);
    words[((w % 32) + 32) % 32].add(w);
  }
  return words.map((s) => s.size);
}

/** Most recent shared access on an SM at or before p, or -1. */
export function lastSharedOn(model: Model, sm: number, p: number): number {
  const si = model.sharedIdx;
  for (let k = upperBound(si, p) - 1, guard = 0; k >= 0 && guard < 4000; k--, guard++)
    if (model.ev.sm[si[k]] === sm) return si[k];
  return -1;
}

/** 32 bank columns rising out of the selected SM. Conflicts stack up and glow red. */
export function Banks3D({ model, layout }: { model: Model; layout: Layout }) {
  const ref = useRef<THREE.InstancedMesh>(null!);
  const tmp = useMemo(() => new THREE.Object3D(), []);
  const col = useMemo(() => new THREE.Color(), []);
  const MAXH = 32;

  useFrame(({ clock }) => {
    const { selectedSM } = useStore.getState();
    const pos = posFor(model);
    const mesh = ref.current;
    let n = 0;
    if (selectedSM !== null) {
      const i = lastSharedOn(model, selectedSM, Math.floor(pos));
      const stacks = i >= 0 ? bankStacks(model, i) : new Array(32).fill(0);
      const age = i >= 0 ? Math.min(1, (pos - i) / 120) : 1;
      const s = layout.sm[selectedSM];
      const bw = TILE / 32;
      for (let b = 0; b < 32; b++) {
        const h = Math.min(MAXH, stacks[b]);
        const bad = h > 1;
        for (let k = 0; k < Math.max(1, h); k++) {
          tmp.position.set(s.x - TILE / 2 + (b + 0.5) * bw, 1.2 + k * 0.16, s.z - TILE / 2 - 0.35);
          tmp.scale.set(bw * 0.82, 0.13, 0.25);
          tmp.updateMatrix();
          mesh.setMatrixAt(n, tmp.matrix);
          if (h === 0) col.copy(C.masked).multiplyScalar(0.35);
          else if (bad) col.copy(C.conflict).multiplyScalar((2.2 - age) * (0.85 + 0.15 * Math.sin(clock.elapsedTime * 14)));
          else col.copy(C.tileHot).multiplyScalar(1.8 - age);
          mesh.setColorAt(n, col);
          n++;
        }
      }
    }
    mesh.count = n;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  });

  return (
    <instancedMesh ref={ref} args={[undefined, undefined, 32 * MAXH]} frustumCulled={false}>
      <boxGeometry args={[1, 1, 1]} />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  );
}
