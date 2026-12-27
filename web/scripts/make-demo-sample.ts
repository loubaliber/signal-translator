// Writes the app's "Try a sample chord" clip: an A minor chord in first
// inversion on the plucked-string timbre. The demo set teaches A minor only in
// root position on sine, organ and e-piano, so this checks that matching works
// on an instrument and voicing it was never taught. Generated, so it carries
// no license or privacy concerns and can be committed.
import { writeFileSync } from 'node:fs';
import { makeRng } from '../src/rng.ts';
import { TIMBRES, renderChord } from '../src/synth.ts';
import { writeWav } from '../src/wav.ts';

const sampleRate = 16000;
const timbre = TIMBRES.find((t) => t.name === 'pluck')!;
const samples = renderChord({ root: 9, quality: 'minor', timbre, rootMidi: 57, inversion: 1, sampleRate }, makeRng(42));
const out = new URL('../public/samples/a-minor-pluck.wav', import.meta.url);
writeFileSync(out, writeWav({ sampleRate, samples }));
console.log(`Wrote ${out.pathname} (${(samples.length / sampleRate).toFixed(2)} s at ${sampleRate} Hz)`);
