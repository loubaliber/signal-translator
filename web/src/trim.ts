// Silence trimming, shared by the app and the evaluation. ESC-50 clips are
// padded to 5 s, often with digital silence, and a taught example from the mic
// usually has silence before and after the sound. Averaging features over that
// silence washes out the sound itself.

export interface TrimOptions {
  /** Analysis frame length in samples (default: 25 ms at 16 kHz). */
  frame?: number;
  /** A frame counts as sound if its RMS is within this many dB of the loudest frame. */
  rangeDb?: number;
  /** Keep at least this many samples (YAMNet needs 0.96 s for one frame). */
  minLength?: number;
}

/** Returns the span from the first to the last frame that isn't silence. */
export function trimSilence(samples: Float32Array, options: TrimOptions = {}): Float32Array {
  const frame = options.frame ?? 400;
  const rangeDb = options.rangeDb ?? 40;
  const minLength = Math.min(samples.length, options.minLength ?? 15600);

  const frames = Math.ceil(samples.length / frame);
  const rms = new Float32Array(frames);
  let peak = 0;
  for (let f = 0; f < frames; f++) {
    let sum = 0;
    const end = Math.min(samples.length, (f + 1) * frame);
    for (let i = f * frame; i < end; i++) sum += samples[i] * samples[i];
    rms[f] = Math.sqrt(sum / (end - f * frame));
    peak = Math.max(peak, rms[f]);
  }
  if (peak === 0) return samples.slice(0, minLength);

  const threshold = peak * 10 ** (-rangeDb / 20);
  let first = 0;
  while (rms[first] < threshold) first++;
  let last = frames - 1;
  while (rms[last] < threshold) last--;

  let start = first * frame;
  let end = Math.min(samples.length, (last + 1) * frame);
  // Pad short sounds symmetrically out to the minimum length.
  if (end - start < minLength) {
    const extra = minLength - (end - start);
    start = Math.max(0, start - Math.floor(extra / 2));
    end = Math.min(samples.length, start + minLength);
    start = Math.max(0, end - minLength);
  }
  return samples.slice(start, end);
}
