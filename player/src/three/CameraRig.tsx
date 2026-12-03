import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OC } from "three-stdlib";
import { useStore } from "../store";
import type { Model } from "../trace/model";
import type { Layout } from "./layout";

export function homeView(layout: Layout) {
  const d = Math.max(layout.width, layout.depth);
  return { pos: new THREE.Vector3(d * 0.05, d * 0.78, d * 0.82), target: new THREE.Vector3(0, 0, 0.6) };
}

/** Orbit controls plus smooth fly-to on SM select, warp follow, and reset. */
export function CameraRig({ model, layout, autoRotate }: { model: Model; layout: Layout; autoRotate: boolean }) {
  const controls = useRef<OC>(null!);
  const { camera } = useThree();
  const goal = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);
  const selectedSM = useStore((s) => s.selectedSM);
  const followWarp = useStore((s) => s.followWarp);
  const resetTick = useStore((s) => (s as any).resetTick ?? 0);

  useEffect(() => {
    const h = homeView(layout);
    camera.position.copy(h.pos);
    controls.current?.target.copy(h.target);
  }, [layout, camera]);

  useEffect(() => {
    if (selectedSM === null) { goal.current = homeView(layout); return; }
    const s = layout.sm[selectedSM];
    goal.current = { pos: new THREE.Vector3(s.x + 1.2, 4.2, s.z + 4.6), target: new THREE.Vector3(s.x, 0.6, s.z) };
  }, [selectedSM, layout]);

  useEffect(() => { goal.current = homeView(layout); }, [resetTick, layout]);

  useFrame((_, dt) => {
    const c = controls.current;
    if (!c) return;
    if (followWarp !== null && model.warpFirst[followWarp] >= 0) {
      const s = layout.sm[model.warpSM[followWarp]];
      goal.current = { pos: new THREE.Vector3(s.x + 1.5, 3.4, s.z + 3.6), target: new THREE.Vector3(s.x, 0.4, s.z) };
    }
    if (goal.current) {
      const k = 1 - Math.exp(-dt * 3.5);
      camera.position.lerp(goal.current.pos, k);
      c.target.lerp(goal.current.target, k);
      if (camera.position.distanceTo(goal.current.pos) < 0.02 && followWarp === null) goal.current = null;
    }
    c.update();
  });

  return (
    <OrbitControls
      ref={controls as any}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      maxPolarAngle={Math.PI * 0.47}
      minDistance={2}
      maxDistance={120}
      autoRotate={autoRotate}
      autoRotateSpeed={0.35}
      onStart={() => (goal.current = null)}
    />
  );
}
