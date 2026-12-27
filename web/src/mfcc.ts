// MFCC baseline features, shared by the app and the evaluation. A clip becomes
// the mean and standard deviation of 13 MFCCs over 32 ms frames (26 numbers).
// The original desktop app used only the mean of 13; the spread adds how the
// sound changes over time, at almost no cost.
import Meyda from 'meyda';

export const MFCC_COEFFS = 13;
const FRAME = 512; // 32 ms at 16 kHz
const HOP = 256;

export function mfccFeatures(samples: Float32Array, sampleRate: number): Float32Array {
  Meyda.bufferSize = FRAME;
  Meyda.sampleRate = sampleRate;
  Meyda.numberOfMFCCCoefficients = MFCC_COEFFS;
  Meyda.windowingFunction = 'hanning';

  const frames: number[][] = [];
  const buffer = new Float32Array(FRAME);
  for (let start = 0; start + FRAME <= Math.max(samples.length, FRAME); start += HOP) {
    buffer.fill(0);
    buffer.set(samples.subarray(start, start + FRAME));
    const mfcc = Meyda.extract('mfcc', buffer) as number[] | null;
    if (mfcc && mfcc.every(Number.isFinite)) frames.push(mfcc);
  }

  const out = new Float32Array(2 * MFCC_COEFFS);
  if (frames.length === 0) return out;
  for (let c = 0; c < MFCC_COEFFS; c++) {
    let sum = 0;
    for (const f of frames) sum += f[c];
    const mean = sum / frames.length;
    let sq = 0;
    for (const f of frames) sq += (f[c] - mean) ** 2;
    out[c] = mean;
    out[MFCC_COEFFS + c] = Math.sqrt(sq / frames.length);
  }
  return out;
}
