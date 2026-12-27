// Chroma features, shared by the app and the evaluation: how much of each of
// the 12 pitch classes (C, C#, ..., B) is present, ignoring octave and tone
// color. A clip becomes the mean of per-frame chroma vectors (12 numbers).
// Long frames (256 ms at 16 kHz) are needed to separate low notes: A3 and
// A#3 are only 13 Hz apart.
import { configureMeyda } from './meyda-config.ts';

export const CHROMA_DIM = 12;
const FRAME = 4096;
const HOP = 2048;
/** Frames quieter than this RMS are skipped, so silence doesn't dilute the mean. */
const MIN_RMS = 1e-3;

export function chromaFeatures(samples: Float32Array, sampleRate: number): Float32Array {
  const Meyda = configureMeyda(FRAME, sampleRate);

  const out = new Float32Array(CHROMA_DIM);
  const buffer = new Float32Array(FRAME);
  let frames = 0;
  for (let start = 0; start < Math.max(1, samples.length - FRAME / 2); start += HOP) {
    buffer.fill(0);
    buffer.set(samples.subarray(start, start + FRAME));
    let sq = 0;
    for (const x of buffer) sq += x * x;
    if (Math.sqrt(sq / FRAME) < MIN_RMS) continue;
    const chroma = Meyda.extract('chroma', buffer) as number[] | null;
    if (!chroma || !chroma.every(Number.isFinite)) continue;
    for (let c = 0; c < CHROMA_DIM; c++) out[c] += chroma[c];
    frames++;
  }
  if (frames > 0) for (let c = 0; c < CHROMA_DIM; c++) out[c] /= frames;
  return out;
}
