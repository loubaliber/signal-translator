import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Calibration, Example } from '../../web/src/matcher.ts';
import { classify, prepare } from '../../web/src/matcher.ts';
import { FORMAT, fromFile, toFile } from '../../web/src/store.ts';

const DIMS = { yamnet: 2, chroma: 2, mfcc: 2 };
const calibration: Calibration = {
  mfcc: { mean: [1, 1], std: [2, 2] },
  thresholds: {
    yamnet: { threshold: 0.5, knownAccepted: 0.9, unknownRejected: 0.8, dataset: 'esc50' },
    chroma: { threshold: 0.5, knownAccepted: 0.9, unknownRejected: 0.8, dataset: 'chords' },
    mfcc: { threshold: 0.5, knownAccepted: 0.9, unknownRejected: 0.8, dataset: 'esc50' },
  },
};
const ex = (label: string, v: number[]): Example => ({
  id: `${label}-${v.join(',')}`,
  label,
  features: { yamnet: v, chroma: v, mfcc: v },
  addedAt: '2026-12-27T00:00:00Z',
});
const examples = [ex('dog', [1, 0]), ex('dog', [0.9, 0.2]), ex('bell', [0, 1])];
const query = (v: number[]) => ({ yamnet: v, chroma: v, mfcc: v });

test('classify picks the label of the nearest example and ranks labels', () => {
  const m = classify(examples, query([1, 0.1]), 'yamnet', 0.5, calibration);
  assert.equal(m.label, 'dog');
  assert.deepEqual(m.ranking.map((r) => r.label), ['dog', 'bell']);
  assert.ok(m.margin > 0);
});

test('classify says "none of these" below the threshold', () => {
  const m = classify(examples, query([-1, -1]), 'yamnet', 0.5, calibration);
  assert.equal(m.label, null);
  assert.equal(m.ranking.length, 2);
});

test('classify with nothing taught returns no label', () => {
  assert.deepEqual(classify([], query([1, 0]), 'chroma', 0.5, calibration), { label: null, ranking: [], margin: 0 });
});

test('MFCC vectors are z-scored with the fixed constants; others are not', () => {
  assert.deepEqual(prepare('mfcc', [3, -1], calibration), [1, -1]);
  assert.deepEqual(prepare('yamnet', [3, -1], calibration), [3, -1]);
});

test('export round-trips and import rejects bad files', () => {
  assert.deepEqual(fromFile(JSON.parse(JSON.stringify(toFile(examples))), DIMS), examples);
  assert.throws(() => fromFile({ format: 'other' }, DIMS), /Not a Rocky Translator export/);
  assert.throws(() => fromFile({ format: FORMAT, version: 1, examples: [{ ...ex('x', [1]) }] }, DIMS), /bad yamnet/);
  assert.throws(() => fromFile({ format: FORMAT, version: 1, examples: [{ ...ex('', [1, 2]) }] }, DIMS), /no label/);
});
