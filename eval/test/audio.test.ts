import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mfccFeatures } from '../../web/src/mfcc.ts';
import { resample } from '../../web/src/resample.ts';
import { trimSilence } from '../../web/src/trim.ts';

function sine(freq: number, rate: number, seconds: number, amp = 0.5): Float32Array {
  return Float32Array.from({ length: Math.round(rate * seconds) }, (_, i) => amp * Math.sin((2 * Math.PI * freq * i) / rate));
}

function rms(x: Float32Array, from = 0, to = x.length): number {
  let s = 0;
  for (let i = from; i < to; i++) s += x[i] * x[i];
  return Math.sqrt(s / (to - from));
}

test('resample keeps an in-band tone and its length', () => {
  const out = resample(sine(1000, 44100, 1), 44100, 16000);
  assert.equal(out.length, 16000);
  const ideal = sine(1000, 16000, 1);
  let err = 0;
  // Skip the edges, where the kernel runs off the signal.
  for (let i = 200; i < 15800; i++) err = Math.max(err, Math.abs(out[i] - ideal[i]));
  assert.ok(err < 2e-3, `max error ${err}`);
});

test('resample removes tones above the new Nyquist frequency', () => {
  const out = resample(sine(10000, 44100, 1), 44100, 16000);
  const ratio = rms(out, 200, out.length - 200) / rms(sine(10000, 44100, 1));
  assert.ok(ratio < 0.01, `10 kHz tone kept ${ratio} of its level`);
});

test('resample is a copy when rates match', () => {
  const x = sine(440, 16000, 0.1);
  assert.deepEqual(resample(x, 16000, 16000), x);
});

test('trimSilence cuts padding but keeps at least the minimum length', () => {
  const rate = 16000;
  const clip = new Float32Array(5 * rate);
  clip.set(sine(440, rate, 2), 2 * rate); // sound from 2 s to 4 s
  const trimmed = trimSilence(clip);
  assert.ok(Math.abs(trimmed.length - 2 * rate) <= 400, `length ${trimmed.length}`);

  const short = new Float32Array(5 * rate);
  short.set(sine(440, rate, 0.2), 2 * rate);
  assert.equal(trimSilence(short).length, 15600);

  assert.equal(trimSilence(new Float32Array(rate)).length, 15600);
});

test('MFCC features: 26 finite numbers that tell two tones apart', () => {
  const a = mfccFeatures(sine(300, 16000, 1), 16000);
  const b = mfccFeatures(sine(3000, 16000, 1), 16000);
  assert.equal(a.length, 26);
  assert.ok(a.every(Number.isFinite));
  assert.notDeepEqual(a, b);
});

test('chroma and MFCC stay correct in either call order (Meyda filter-bank cache)', async () => {
  const { chromaFeatures } = await import('../../web/src/chroma.ts');
  const tone = sine(220, 16000, 1); // A3
  const mfccBefore = mfccFeatures(tone, 16000);
  const chroma = chromaFeatures(tone, 16000);
  assert.equal(chroma.indexOf(Math.max(...chroma)), 9, 'A should be the strongest pitch class');
  const mfccAfter = mfccFeatures(tone, 16000);
  for (let i = 0; i < mfccBefore.length; i++) assert.ok(Math.abs(mfccBefore[i] - mfccAfter[i]) < 1e-4);
});
