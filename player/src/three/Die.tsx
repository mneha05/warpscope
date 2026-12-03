import { useMemo, useRef } from "react";
import { useFrame, type ThreeEvent } from "@react-three/fiber";
import * as THREE from "three";
import { posFor, useStore } from "../store";
import { EV } from "../trace/types";
import { STATE, warpState, type Model } from "../trace/model";
import { TILE, type Layout } from "./layout";
import { C } from "./palette";

const WINDOW = 160; // events of history that light an SM

export function Die({ model, layout }: { model: Model; layout: Layout }) {
  const sms = model.header.gpu.sm_count;
  const tiles = useRef<THREE.InstancedMesh>(null!);
  const dram = useRef<THREE.InstancedMesh>(null!);
  const tmp = useMemo(() => new THREE.Object3D(), []);
  const col = useMemo(() => new THREE.Color(), []);
  const act = useMemo(() => new Float32Array(sms), [sms]);
  const conf = useMemo(() => new Float32Array(sms), [sms]);
  const dramHeat = useMemo(() => new Float32Array(layout.dram.length), [layout]);
  const smWarps = useMemo(() => {
    const lists: number[][] = Array.from({ length: sms }, () => []);
    for (let w = 0; w < model.nWarps; w++) if (model.warpFirst[w] >= 0) lists[model.warpSM[w]].push(w);
    return lists;
  }, [model, sms]);

  useFrame(() => {
    const { heat, selectedSM } = useStore.getState();
    const pos = posFor(model);
    const ev = model.ev;
    const p = Math.floor(pos);
    act.fill(0);
    conf.fill(0);
    dramHeat.fill(0);
    for (let i = Math.max(0, p - WINDOW); i <= p && i < ev.n; i++) {
      const age = 1 - (p - i) / WINDOW;
      const s = ev.sm[i];
      act[s] += age;
      const t = ev.type[i];
      if ((t === EV.SHARED_LOAD || t === EV.SHARED_STORE) && ev.degree[i] > 1)
        conf[s] = Math.max(conf[s], age * Math.min(1, ev.degree[i] / 8));
      if (t === EV.GLOBAL_LOAD || t === EV.GLOBAL_STORE) {
        const seg = Math.floor(ev.base[i] / 128);
        dramHeat[seg % dramHeat.length] += age * ev.segments[i] * 0.15;
      }
    }
    for (let s = 0; s < sms; s++) {
      const L = layout.sm[s];
      const a = Math.min(1, act[s] / model.activityMax);
      if (heat) {
        let stalled = 0, live = 0;
        for (const w of smWarps[s]) {
          const st = warpState(model, w, p);
          if (st === STATE.IDLE || st === STATE.DONE) continue;
          live++;
          if (st === STATE.MEMORY || st === STATE.BARRIER) stalled++;
        }
        col.copy(C.heatLo).lerp(C.heatHi, live ? stalled / live : 0).multiplyScalar(0.4 + 0.8 * (live ? 1 : 0.2));
      } else {
        col.copy(C.tileIdle).lerp(C.tileHot, a * 0.55);
        if (conf[s] > 0) col.lerp(C.conflict, conf[s]).multiplyScalar(1 + conf[s] * 1.5);
      }
      if (selectedSM === s) col.offsetHSL(0, 0, 0.08);
      tmp.position.set(L.x, -0.1, L.z);
      tmp.scale.set(1, selectedSM === s ? 1.6 : 1, 1);
      tmp.updateMatrix();
      tiles.current.setMatrixAt(s, tmp.matrix);
      tiles.current.setColorAt(s, col);
    }
    tiles.current.instanceMatrix.needsUpdate = true;
    if (tiles.current.instanceColor) tiles.current.instanceColor.needsUpdate = true;
    for (let k = 0; k < layout.dram.length; k++) {
      col.copy(C.dram).lerp(C.dramHot, Math.min(1, dramHeat[k])).multiplyScalar(1 + Math.min(2, dramHeat[k]));
      dram.current.setColorAt(k, col);
    }
    if (dram.current.instanceColor) dram.current.instanceColor.needsUpdate = true;
  });

  const onDouble = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.instanceId !== undefined) useStore.getState().set({ selectedSM: e.instanceId, panel: "banks" });
  };

  const dramInit = useMemo(() => {
    const m = new THREE.Object3D();
    return layout.dram.map((d) => {
      m.position.set(d.x, 0.2, d.z);
      m.updateMatrix();
      return m.matrix.clone();
    });
  }, [layout]);

  return (
    <group>
      <mesh position={[0, -0.32, 0]} receiveShadow>
        <boxGeometry args={[layout.width + 8.5, 0.2, layout.depth + 1.6]} />
        <meshStandardMaterial color={C.plate} metalness={0.6} roughness={0.5} />
      </mesh>
      <mesh position={[0, -0.12, 0]}>
        <boxGeometry args={[layout.width, 0.16, 2.2]} />
        <meshStandardMaterial color={C.l2} emissive={"#0ea5e9"} emissiveIntensity={0.08} metalness={0.3} roughness={0.4} />
      </mesh>
      <instancedMesh ref={tiles} args={[undefined, undefined, sms]} onDoubleClick={onDouble}>
        <boxGeometry args={[TILE, 0.2, TILE]} />
        <meshStandardMaterial toneMapped={false} metalness={0.2} roughness={0.35} />
      </instancedMesh>
      <instancedMesh
        ref={(r) => {
          if (!r) return;
          dram.current = r;
          dramInit.forEach((mx, i) => r.setMatrixAt(i, mx));
          r.instanceMatrix.needsUpdate = true;
        }}
        args={[undefined, undefined, layout.dram.length]}
      >
        <boxGeometry args={[1.4, 0.6, (layout.depth - 2) / 6 - 0.5]} />
        <meshStandardMaterial toneMapped={false} metalness={0.4} roughness={0.3} />
      </instancedMesh>
    </group>
  );
}
