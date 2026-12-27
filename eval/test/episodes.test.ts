import assert from 'node:assert/strict';
import { test } from 'node:test';
import { type Item, eligibleLabels, sampleEpisode, sampleEpisodes } from '../src/episodes.ts';
import { parseEsc50Csv, esc50Items } from '../src/esc50.ts';
import { makeRng } from '../src/rng.ts';
import { episodeAccuracy, meanCI95 } from '../src/stats.ts';

/** 8 labels x 4 groups x 3 clips each. */
function synthetic(): Item[] {
  const items: Item[] = [];
  for (let l = 0; l < 8; l++)
    for (let g = 0; g < 4; g++)
      for (let c = 0; c < 3; c++) items.push({ id: `L${l}-G${g}-C${c}`, label: `L${l}`, group: `L${l}/G${g}` });
  return items;
}

test('support and query never share a group or a clip', () => {
  const items = synthetic();
  for (const shots of [1, 3, 5]) {
    const episodes = sampleEpisodes(items, { ways: 5, shots, queries: 4 }, 300, makeRng(7));
    for (const ep of episodes) {
      const supportGroups = new Set(ep.support.map((i) => i.group));
      assert.ok(ep.query.every((q) => !supportGroups.has(q.group)));
      const ids = [...ep.support, ...ep.query].map((i) => i.id);
      assert.equal(new Set(ids).size, ids.length);
    }
  }
});

test('episode shape matches the spec', () => {
  const ep = sampleEpisode(synthetic(), { ways: 5, shots: 3, queries: 2 }, makeRng(1));
  assert.equal(ep.labels.length, 5);
  assert.equal(new Set(ep.labels).size, 5);
  for (const label of ep.labels) {
    assert.equal(ep.support.filter((i) => i.label === label).length, 3);
    assert.equal(ep.query.filter((i) => i.label === label).length, 2);
  }
});

test('same seed gives the same episodes; different seed differs', () => {
  const items = synthetic();
  const spec = { ways: 5, shots: 1, queries: 3 };
  const a = sampleEpisodes(items, spec, 20, makeRng(42));
  const b = sampleEpisodes(items, spec, 20, makeRng(42));
  const c = sampleEpisodes(items, spec, 20, makeRng(43));
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, c);
});

test('labels that cannot fill both sides without leakage are excluded', () => {
  const items = synthetic();
  // L0: one big group only, so any support would leave no other group for queries.
  const oneGroup = items.filter((i) => i.label !== 'L0');
  for (let c = 0; c < 12; c++) oneGroup.push({ id: `L0-only-${c}`, label: 'L0', group: 'L0/only' });
  assert.ok(!eligibleLabels(oneGroup, { ways: 5, shots: 1, queries: 1 }).includes('L0'));
  assert.ok(eligibleLabels(items, { ways: 5, shots: 1, queries: 1 }).includes('L0'));
  assert.throws(() => sampleEpisode(items, { ways: 9, shots: 1, queries: 1 }, makeRng(1)), /Only 8 labels/);
});

test('nearest-neighbor accuracy and confidence interval', () => {
  const items = synthetic();
  const ep = sampleEpisode(items, { ways: 5, shots: 1, queries: 2 }, makeRng(3));
  // One-hot features by label: every query should be classified correctly.
  const labelIndex = new Map(ep.labels.map((l, i) => [l, i]));
  const byId = new Map(items.map((i) => [i.id, i]));
  const oneHot = (id: string) => {
    const v = new Array(5).fill(0);
    v[labelIndex.get(byId.get(id)!.label)!] = 1;
    return v;
  };
  assert.equal(episodeAccuracy(ep, oneHot), 1);

  const { mean, half } = meanCI95([0.6, 0.8, 1.0, 0.8]);
  assert.ok(Math.abs(mean - 0.8) < 1e-12);
  assert.ok(Math.abs(half - 1.96 * Math.sqrt(0.08 / 3 / 4)) < 1e-12);
});

test('ESC-50 CSV parsing and grouping', () => {
  const csv = [
    'filename,fold,target,category,esc10,src_file,take',
    '1-100032-A-0.wav,1,0,dog,True,100032,A',
    '1-100038-A-14.wav,1,14,chirping_birds,False,100038,A',
    '1-100038-B-14.wav,1,14,chirping_birds,False,100038,B',
  ].join('\n');
  const rows = parseEsc50Csv(csv);
  assert.equal(rows.length, 3);
  assert.deepEqual(rows[0], { filename: '1-100032-A-0.wav', fold: 1, target: 0, category: 'dog', esc10: true, srcFile: '100032', take: 'A' });
  const items = esc50Items(rows);
  assert.equal(items[1].group, items[2].group);
  assert.equal(items[1].label, 'chirping_birds');
  assert.throws(() => parseEsc50Csv('wrong,header\n'), /Unexpected ESC-50 header/);
});

test("groupScope 'episode' keeps support and query groups disjoint across labels", () => {
  // Groups shared across labels, like timbres in the chord set.
  const items: Item[] = [];
  for (let l = 0; l < 6; l++)
    for (let g = 0; g < 6; g++)
      for (let c = 0; c < 4; c++) items.push({ id: `L${l}-T${g}-${c}`, label: `L${l}`, group: `T${g}` });
  for (const shots of [1, 3, 5]) {
    for (const ep of sampleEpisodes(items, { ways: 5, shots, queries: 5, groupScope: 'episode' }, 200, makeRng(shots))) {
      const supportGroups = new Set(ep.support.map((i) => i.group));
      assert.ok(ep.query.every((q) => !supportGroups.has(q.group)));
      for (const label of ep.labels) {
        assert.equal(ep.support.filter((i) => i.label === label).length, shots);
        assert.equal(ep.query.filter((i) => i.label === label).length, 5);
      }
    }
  }
});
