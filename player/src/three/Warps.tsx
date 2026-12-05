import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { posFor, useStore } from "../store";
import { STATE, warpCursor, warpState, type Model } from "../trace/model";
import { lanePos, type Layout } from "./layout";
import { C } from "./palette";

const vert = /* glsl */ `
  attribute vec3 color;
  attribute float size;
  varying vec3 vColor;
  void main() {
    vColor = color;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = size * (260.0 / -mv.z);
    gl_Position = projectionMatrix * mv;
  }
`;
const frag = /* glsl */ `
  varying vec3 vColor;
  void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r = length(d);
    if (r > 0.5) discard;
    float core = smoothstep(0.5, 0.0, r);
    gl_FragColor = vec4(vColor * (0.6 + core * 1.6), core);
  }
`;

const LIFT = [0, 0.55, 0.32, 0.16, 0]; // y offset by STATE

export function Warps({ model, layout }: { model: Model; layout: Layout }) {
  const max = model.nWarps * 32;
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(max * 3), 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(max * 3), 3));
    g.setAttribute("size", new THREE.BufferAttribute(new Float32Array(max), 1));
    return g;
  }, [max]);
  const mat = useMemo(
    () => new THREE.ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, transparent: true, depthWrite: false,
      blending: THREE.AdditiveBlending, toneMapped: false,
    }),
    [],
  );
  const tmp = useMemo(() => [0, 0, 0], []);
  const col = useMemo(() => new THREE.Color(), []);
  const ref = useRef<THREE.Points>(null!);

  useFrame(({ clock }) => {
    const { followWarp, soloWarp, selectedLine } = useStore.getState();
    const pos = posFor(model);
    const p = Math.floor(pos);
    const t = clock.elapsedTime;
    const P = geo.attributes.position.array as Float32Array;
    const Cc = geo.attributes.color.array as Float32Array;
    const S = geo.attributes.size.array as Float32Array;
    let n = 0;
    for (let w = 0; w < model.nWarps; w++) {
      const st = warpState(model, w, p);
      if (st === STATE.IDLE || st === STATE.DONE) continue;
      const k = warpCursor(model, w, p);
      const ei = model.warpEvents[w][k];
      const mask = model.ev.mask[ei];
      const onLine = selectedLine !== null && model.lineOf[model.ev.instr[ei]] === selectedLine;
      const base = st === STATE.MEMORY ? C.memory : st === STATE.BARRIER ? C.barrier : C.issue;
      const fresh = Math.max(0, 1 - (p - ei) / 40);
      const dim = soloWarp !== null && soloWarp !== w ? 0.12 : 1;
      const focus = followWarp === w || onLine ? 1.8 : 1;
      for (let l = 0; l < 32; l++) {
        lanePos(layout, model.warpSM[w], model.warpSlot[w], l, tmp);
        const on = (mask >>> l) & 1;
        const bob = Math.sin(t * 2.2 + l * 0.7 + w) * 0.04;
        P[n * 3] = tmp[0];
        P[n * 3 + 1] = 0.12 + LIFT[st] * (on ? 1 : 0.4) + bob * (on ? 1 : 0.3);
        P[n * 3 + 2] = tmp[2];
        if (on) col.copy(base).multiplyScalar((0.55 + fresh * 0.9) * dim * focus);
        else col.copy(C.masked).multiplyScalar(0.5 * dim);
        Cc[n * 3] = col.r; Cc[n * 3 + 1] = col.g; Cc[n * 3 + 2] = col.b;
        S[n] = on ? 0.11 + fresh * 0.05 : 0.06;
        n++;
      }
    }
    geo.setDrawRange(0, n);
    geo.attributes.position.needsUpdate = true;
    geo.attributes.color.needsUpdate = true;
    geo.attributes.size.needsUpdate = true;
  });

  return <points ref={ref} geometry={geo} material={mat} frustumCulled={false} />;
}
