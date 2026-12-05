import { Suspense, useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { EffectComposer, Bloom, Vignette } from "@react-three/postprocessing";
import { Stars } from "@react-three/drei";
import type { Model } from "../trace/model";
import { useStore } from "../store";
import { makeLayout } from "./layout";
import { Die } from "./Die";
import { Warps } from "./Warps";
import { Beams } from "./Beams";
import { Banks3D } from "./Banks3D";
import { CameraRig } from "./CameraRig";
import { C } from "./palette";

export function Scene({ model, autoRotate = false, bloom = true }: { model: Model; autoRotate?: boolean; bloom?: boolean }) {
  const layout = useMemo(
    () => makeLayout(model.header.gpu.sm_count, model.header.gpu.warps_per_sm),
    [model],
  );
  return (
    <Canvas
      dpr={[1, 2]}
      gl={{ antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" }}
      camera={{ fov: 42, near: 0.1, far: 500 }}
      onPointerMissed={(e) => e.type === "dblclick" && useStore.getState().set({ selectedSM: null, followWarp: null })}
    >
      <color attach="background" args={[C.bg]} />
      <fog attach="fog" args={[C.bg, 40, 110]} />
      <ambientLight intensity={0.35} />
      <directionalLight position={[10, 20, 8]} intensity={0.9} color="#c7d2fe" />
      <pointLight position={[0, 6, 0]} intensity={30} color="#22d3ee" distance={30} />
      <Stars radius={120} depth={40} count={1500} factor={3} saturation={0} fade speed={0.4} />
      <Suspense fallback={null}>
        <Die model={model} layout={layout} />
        <Warps model={model} layout={layout} />
        <Beams model={model} layout={layout} />
        <Banks3D model={model} layout={layout} />
      </Suspense>
      <CameraRig model={model} layout={layout} autoRotate={autoRotate} />
      {bloom && (
        <EffectComposer multisampling={0}>
          <Bloom intensity={1.25} luminanceThreshold={0.25} luminanceSmoothing={0.3} mipmapBlur />
          <Vignette eskil={false} offset={0.2} darkness={0.75} />
        </EffectComposer>
      )}
    </Canvas>
  );
}
