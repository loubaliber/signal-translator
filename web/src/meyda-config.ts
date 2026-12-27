// Meyda is a global singleton that caches its mel and chroma filter banks and
// only rebuilds them when the number of bands changes, not when the frame
// size or sample rate does. MFCC (512-sample frames) and chroma (4096) share
// it, so whichever ran first left a filter bank of the wrong size for the
// other, and its features came out as zeros. Always configure through here.
import Meyda from 'meyda';

let current = '';

export function configureMeyda(bufferSize: number, sampleRate: number): typeof Meyda {
  const key = `${bufferSize}@${sampleRate}`;
  if (key !== current) {
    const cache = Meyda as unknown as { melFilterBank?: unknown; chromaFilterBank?: unknown };
    cache.melFilterBank = undefined;
    cache.chromaFilterBank = undefined;
    Meyda.bufferSize = bufferSize;
    Meyda.sampleRate = sampleRate;
    current = key;
  }
  Meyda.windowingFunction = 'hanning';
  return Meyda;
}
