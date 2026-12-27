// Demo set: a few chords taught from generated audio, so the app does
// something useful before anyone touches the microphone. Same synthesizer and
// seed handling as the evaluation's chord set.
import { makeRng } from './rng.ts';
import { type Quality, TIMBRES, chordLabel, renderChord } from './synth.ts';
import { YAMNET_SAMPLE_RATE } from './yamnet.ts';

const CHORDS: [root: number, quality: Quality][] = [
  [0, 'major'], // C major
  [5, 'major'], // F major
  [7, 'major'], // G major
  [9, 'minor'], // A minor
];
const DEMO_TIMBRES = ['sine', 'organ', 'epiano'];

export function demoClips(seed = 1): { label: string; samples: Float32Array }[] {
  const rng = makeRng(seed);
  const clips: { label: string; samples: Float32Array }[] = [];
  for (const [root, quality] of CHORDS) {
    for (const name of DEMO_TIMBRES) {
      const timbre = TIMBRES.find((t) => t.name === name)!;
      const samples = renderChord(
        { root, quality, timbre, rootMidi: 48 + root, inversion: 0, sampleRate: YAMNET_SAMPLE_RATE },
        rng,
      );
      clips.push({ label: chordLabel(root, quality), samples });
    }
  }
  return clips;
}
