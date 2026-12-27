// Additive synthesizer for the generated chord dataset. Each timbre is a set
// of harmonic weights and per-harmonic decay rates, so the same chord can
// sound like a sine pad, an organ or a plucked string.
import type { Rng } from './rng.ts';

export const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;
export const QUALITIES = { major: [0, 4, 7], minor: [0, 3, 7] } as const;
export type Quality = keyof typeof QUALITIES;

export interface Timbre {
  name: string;
  /** Amplitude of harmonic k (1-based). */
  weight: (k: number) => number;
  /** Exponential decay rate of harmonic k, per second (0 = sustained). */
  decay: (k: number) => number;
}

export const TIMBRES: Timbre[] = [
  { name: 'sine', weight: (k) => (k === 1 ? 1 : 0), decay: () => 0 },
  { name: 'saw', weight: (k) => 1 / k, decay: () => 0 },
  { name: 'square', weight: (k) => (k % 2 === 1 ? 1 / k : 0), decay: () => 0 },
  {
    name: 'organ',
    weight: (k) => ({ 1: 1, 2: 0.8, 3: 0.6, 4: 0.4, 6: 0.3, 8: 0.2 })[k] ?? 0,
    decay: () => 0,
  },
  { name: 'pluck', weight: (k) => 1 / k ** 1.5, decay: (k) => 1.5 + 0.8 * k },
  { name: 'epiano', weight: (k) => 1 / k ** 2, decay: (k) => 0.8 + 0.5 * k },
];

export const midiToHz = (midi: number) => 440 * 2 ** ((midi - 69) / 12);

export interface ChordSpec {
  /** Pitch class of the root, 0 = C. */
  root: number;
  quality: Quality;
  timbre: Timbre;
  /** MIDI number of the root in root position (e.g. 48-59 for octave 3). */
  rootMidi: number;
  /** 0 = root position, 1 = first inversion, 2 = second inversion. */
  inversion: 0 | 1 | 2;
  sampleRate: number;
}

export function chordLabel(root: number, quality: Quality): string {
  return `${NOTE_NAMES[root]} ${quality}`;
}

/** MIDI notes of the chord after inversion: the lowest notes move up an octave. */
export function chordNotes(rootMidi: number, quality: Quality, inversion: number): number[] {
  const notes = QUALITIES[quality].map((i) => rootMidi + i);
  for (let i = 0; i < inversion; i++) notes.push(notes.shift()! + 12);
  return notes;
}

/**
 * Renders one chord with random performance variation: length, attack,
 * per-note detune and level, background noise, and silence before and after.
 */
export function renderChord(spec: ChordSpec, rng: Rng): Float32Array {
  const { sampleRate, timbre } = spec;
  const nyquist = sampleRate / 2;
  const between = (lo: number, hi: number) => lo + (hi - lo) * rng();

  const soundSeconds = between(1.0, 2.0);
  const lead = Math.round(between(0.05, 0.5) * sampleRate);
  const tail = Math.round(between(0.05, 0.5) * sampleRate);
  const soundLength = Math.round(soundSeconds * sampleRate);
  const attack = between(0.005, 0.05) * sampleRate;
  const release = 0.05 * sampleRate;
  const out = new Float32Array(lead + soundLength + tail);

  for (const midi of chordNotes(spec.rootMidi, spec.quality, spec.inversion)) {
    const cents = between(-10, 10);
    const f0 = midiToHz(midi) * 2 ** (cents / 1200);
    const level = between(0.7, 1.0);
    for (let k = 1; k * f0 < nyquist * 0.95; k++) {
      const w = timbre.weight(k);
      if (w === 0) continue;
      const decay = timbre.decay(k);
      const phase = rng() * 2 * Math.PI;
      const step = (2 * Math.PI * k * f0) / sampleRate;
      for (let i = 0; i < soundLength; i++) {
        out[lead + i] += level * w * Math.exp(-decay * (i / sampleRate)) * Math.sin(phase + step * i);
      }
    }
  }

  // Envelope, then scale to a random peak level.
  let peak = 0;
  for (let i = 0; i < soundLength; i++) {
    const env = Math.min(1, i / attack, (soundLength - 1 - i) / release);
    out[lead + i] *= env;
    peak = Math.max(peak, Math.abs(out[lead + i]));
  }
  const gain = between(0.2, 0.8) / (peak || 1);
  for (let i = 0; i < out.length; i++) out[i] *= gain;

  // White background noise 25-45 dB below the signal's peak.
  const noise = gain * peak * 10 ** (-between(25, 45) / 20);
  for (let i = 0; i < out.length; i++) out[i] += noise * (2 * rng() - 1);
  return out;
}
