// Writes the synthetic test clip used by the spike: a 1.5 s A minor chord
// (A3, C4, E4) at 16 kHz. It is generated, so it carries no license or
// privacy concerns and can be committed.
import { writeFileSync } from 'node:fs';
import { writeWav } from '../src/wav.ts';

const sampleRate = 16000;
const seconds = 1.5;
const freqs = [220.0, 261.63, 329.63];
const fade = 0.02 * sampleRate;

const samples = new Float32Array(Math.round(seconds * sampleRate));
for (let i = 0; i < samples.length; i++) {
  const t = i / sampleRate;
  let x = 0;
  for (const f of freqs) x += Math.sin(2 * Math.PI * f * t);
  const envelope = Math.min(1, i / fade, (samples.length - 1 - i) / fade);
  samples[i] = (0.25 * x * envelope);
}

const out = new URL('../public/samples/a-minor-chord.wav', import.meta.url);
writeFileSync(out, writeWav({ sampleRate, samples }));
console.log(`Wrote ${out.pathname} (${samples.length} samples at ${sampleRate} Hz)`);
