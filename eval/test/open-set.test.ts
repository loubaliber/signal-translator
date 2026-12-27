import assert from 'node:assert/strict';
import { test } from 'node:test';
import { type Item, sampleOpenEpisode } from '../src/episodes.ts';
import { makeRng } from '../src/rng.ts';
import { auroc, episodeOpenSetAuroc } from '../src/stats.ts';

/** 12 labels x 4 groups x 3 clips each. */
function synthetic(): Item[] {
  const items: Item[] = [];
  for (let l = 0; l < 12; l++)
    for (let g = 0; g < 4; g++)
      for (let c = 0; c < 3; c++) items.push({ id: `L${l}-G${g}-C${c}`, label: `L${l}`, group: `L${l}/G${g}` });
  return items;
}

test('auroc: perfect, reversed, chance and ties', () => {
  assert.equal(auroc([0.9, 0.8], [0.1, 0.2]), 1);
  assert.equal(auroc([0.1, 0.2], [0.9, 0.8]), 0);
  assert.equal(auroc([0.5], [0.5]), 0.5);
  assert.equal(auroc([0.9, 0.1], [0.5, 0.5]), 0.5);
});

test('open episode: unknown labels have queries but no support', () => {
  const rng = makeRng(5);
  for (let i = 0; i < 200; i++) {
    const ep = sampleOpenEpisode(synthetic(), { ways: 5, shots: 3, queries: 4 }, 5, rng);
    assert.equal(ep.labels.length, 5);
    assert.equal(ep.unknownLabels.length, 5);
    const known = new Set(ep.labels);
    assert.ok(ep.unknownLabels.every((l) => !known.has(l)));
    assert.ok(ep.support.every((s) => known.has(s.label)));
    assert.ok(ep.query.every((q) => known.has(q.label)));
    assert.ok(ep.unknown.every((q) => !known.has(q.label)));
    assert.equal(ep.unknown.length, 20);
    const supportGroups = new Set(ep.support.map((s) => s.group));
    assert.ok([...ep.query, ...ep.unknown].every((q) => !supportGroups.has(q.group)));
  }
});

test('open-set AUROC is 1 when unknown labels sit far from all support', () => {
  const ep = sampleOpenEpisode(synthetic(), { ways: 5, shots: 1, queries: 2 }, 5, makeRng(9));
  const known = new Set(ep.labels);
  // Known labels point along x, unknown along y.
  const features = (id: string) => (known.has(id.split('-')[0]) ? [1, 0.01] : [0.01, 1]);
  assert.equal(episodeOpenSetAuroc(ep, features), 1);
});
