// "Hear your kernel": every shared-memory bank is a note in a pentatonic scale.
// Clean accesses ring as chords, conflicts stutter with grit, barriers drone,
// scattered global loads crackle like static.

const PENTA = [0, 2, 4, 7, 9];

export function bankFreq(bank: number) {
  const k = bank % 10; // two octaves
  const oct = Math.floor(k / 5);
  return 261.63 * Math.pow(2, (PENTA[k % 5] + 12 * oct) / 12);
}

function distortionCurve(amount: number) {
  const n = 1024, curve = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / n - 1;
    curve[i] = ((3 + amount) * x * 20 * (Math.PI / 180)) / (Math.PI + amount * Math.abs(x));
  }
  return curve;
}

export class KernelSynth {
  ctx: AudioContext;
  master: GainNode;
  limiter: DynamicsCompressorNode;
  drone: OscillatorNode;
  droneGain: GainNode;
  noise: AudioBuffer;
  private lastChord = 0;

  constructor() {
    this.ctx = new AudioContext();
    this.limiter = this.ctx.createDynamicsCompressor();
    this.limiter.threshold.value = -10;
    this.limiter.ratio.value = 20;
    this.limiter.attack.value = 0.002;
    this.master = this.ctx.createGain();
    this.master.gain.value = 0.6;
    this.master.connect(this.limiter).connect(this.ctx.destination);
    // barrier drone: a low sine whose gain follows the number of waiting warps
    this.drone = this.ctx.createOscillator();
    this.drone.type = "sine";
    this.drone.frequency.value = 55;
    const lfo = this.ctx.createOscillator();
    lfo.frequency.value = 0.3;
    const lfoGain = this.ctx.createGain();
    lfoGain.gain.value = 2;
    lfo.connect(lfoGain).connect(this.drone.frequency);
    this.droneGain = this.ctx.createGain();
    this.droneGain.gain.value = 0;
    this.drone.connect(this.droneGain).connect(this.master);
    this.drone.start();
    lfo.start();
    this.noise = this.ctx.createBuffer(1, this.ctx.sampleRate * 0.05, this.ctx.sampleRate);
    const d = this.noise.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  }

  setVolume(v: number) { this.master.gain.setTargetAtTime(v, this.ctx.currentTime, 0.05); }
  resume() { return this.ctx.resume(); }
  suspend() { this.droneGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05); }

  private tone(freq: number, at: number, dur: number, gain: number, grit = 0) {
    const o = this.ctx.createOscillator();
    o.type = grit ? "sawtooth" : "triangle";
    o.frequency.value = freq;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(gain, at + 0.006);
    g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
    let node: AudioNode = o;
    if (grit) {
      const ws = this.ctx.createWaveShaper();
      ws.curve = distortionCurve(40 * grit);
      o.connect(ws);
      node = ws;
    }
    node.connect(g).connect(this.master);
    o.start(at);
    o.stop(at + dur + 0.02);
  }

  /** A shared access: banks in use and the conflict degree. */
  shared(banksUsed: number[], degree: number, lead = 0.03) {
    const now = this.ctx.currentTime + lead;
    if (now - this.lastChord < 0.07) return;
    this.lastChord = now;
    const notes = [...new Set(banksUsed.map((b) => b % 10))].slice(0, 4);
    if (degree <= 1) {
      notes.forEach((b, k) => this.tone(bankFreq(b), now + k * 0.004, 0.32, 0.09));
    } else {
      const steps = Math.min(degree, 8);
      for (let s = 0; s < steps; s++)
        this.tone(bankFreq(notes[s % notes.length] ?? 0) * (s % 2 ? 1.06 : 1), now + s * 0.028, 0.06, 0.1, Math.min(1, degree / 16));
    }
  }

  /** A global access: coalesced is a soft click, scattered is crackle. */
  global(segments: number, lead = 0.03) {
    const now = this.ctx.currentTime + lead;
    const crackles = segments > 2 ? Math.min(6, Math.ceil(segments / 6)) : 1;
    for (let k = 0; k < crackles; k++) {
      const src = this.ctx.createBufferSource();
      src.buffer = this.noise;
      const f = this.ctx.createBiquadFilter();
      f.type = segments > 2 ? "highpass" : "bandpass";
      f.frequency.value = segments > 2 ? 3000 + Math.random() * 3000 : 1800;
      const g = this.ctx.createGain();
      const t = now + k * (0.008 + Math.random() * 0.02);
      g.gain.setValueAtTime(segments > 2 ? 0.05 : 0.07, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + (segments > 2 ? 0.02 : 0.012));
      src.connect(f).connect(g).connect(this.master);
      src.start(t);
      src.stop(t + 0.05);
    }
  }

  /** Fraction of live warps waiting at a barrier, 0..1. */
  barrier(frac: number) {
    this.droneGain.gain.setTargetAtTime(Math.min(0.25, frac * 0.3), this.ctx.currentTime, 0.08);
  }
}
