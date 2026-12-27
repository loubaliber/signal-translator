// Generates the chord dataset into eval/data/chords/: 24 chords (12 roots x
// major/minor) x 6 timbres x 4 takes = 576 clips at 16 kHz, plus
// meta/chords.csv. Deterministic for a given seed, so it is regenerated
// rather than committed.
//
// The leakage group is the timbre: an episode never teaches with one timbre
// and tests on the same one, so a method has to recognize the chord itself,
// not the instrument.
//
// Usage: node scripts/make-chords.ts [--seed 1]
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { writeWav } from '../../web/src/wav.ts';
import { makeRng } from '../src/rng.ts';
import { NOTE_NAMES, type Quality, TIMBRES, chordLabel, renderChord } from '../../web/src/synth.ts';

const { values } = parseArgs({ options: { seed: { type: 'string', default: '1' } } });
const SAMPLE_RATE = 16000;
const TAKES = 4;

const root = new URL('../data/chords/', import.meta.url).pathname;
rmSync(root, { recursive: true, force: true });
mkdirSync(`${root}audio`, { recursive: true });
mkdirSync(`${root}meta`, { recursive: true });

const rng = makeRng(Number(values.seed));
const rows = ['filename,label,timbre,root,quality,root_midi,inversion'];
for (let pc = 0; pc < 12; pc++) {
  for (const quality of ['major', 'minor'] as Quality[]) {
    for (const timbre of TIMBRES) {
      for (let take = 0; take < TAKES; take++) {
        const rootMidi = 48 + pc + 12 * Math.floor(rng() * 2); // octave 3 or 4
        const inversion = Math.floor(rng() * 3) as 0 | 1 | 2;
        const samples = renderChord({ root: pc, quality, timbre, rootMidi, inversion, sampleRate: SAMPLE_RATE }, rng);
        const filename = `${NOTE_NAMES[pc].replace('#', 's')}-${quality}-${timbre.name}-${take}.wav`;
        writeFileSync(`${root}audio/${filename}`, writeWav({ sampleRate: SAMPLE_RATE, samples }));
        rows.push([filename, chordLabel(pc, quality), timbre.name, pc, quality, rootMidi, inversion].join(','));
      }
    }
  }
}
writeFileSync(`${root}meta/chords.csv`, `${rows.join('\n')}\n`);
console.log(`Wrote ${rows.length - 1} clips to ${root}`);
