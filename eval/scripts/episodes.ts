// Samples 5-way 1/3/5-shot episodes for a dataset and writes them to
// eval/out/, plus open-set episodes that add 5 unknown labels. Needs only the metadata, not the audio.
//
// Usage: node scripts/episodes.ts --dataset esc50|speech|chords [--episodes 600] [--seed 1]
import { mkdirSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { getDataset } from '../src/datasets.ts';
import { eligibleLabels, sampleEpisodes, sampleOpenEpisode } from '../src/episodes.ts';
import { makeRng } from '../src/rng.ts';

const { values } = parseArgs({
  options: {
    dataset: { type: 'string' },
    episodes: { type: 'string', default: '600' },
    seed: { type: 'string', default: '1' },
  },
});
const key = values.dataset ?? 'esc50';
const dataset = getDataset(key);
const count = Number(values.episodes);
const seed = Number(values.seed);

// Episodes only need ids, labels and groups.
const items = dataset.clips().map(({ id, label, group }) => ({ id, label, group }));
const labels = new Set(items.map((i) => i.label)).size;
const groups = new Set(items.map((i) => i.group)).size;
console.log(`${dataset.name}: ${items.length} clips, ${labels} labels, ${groups} groups (${dataset.groupBy})`);

const outDir = new URL('../out/', import.meta.url).pathname;
mkdirSync(outDir, { recursive: true });

for (const shots of [1, 3, 5]) {
  const spec = { ways: 5, shots, queries: 5, groupScope: dataset.groupScope };
  const eligible = eligibleLabels(items, spec);
  // A separate stream per shot count, so changing one setting doesn't reshuffle the others.
  const episodes = sampleEpisodes(items, spec, count, makeRng(seed * 1000 + shots));
  const file = `${outDir}${key}-5way-${shots}shot-seed${seed}.json`;
  writeFileSync(file, JSON.stringify({ dataset: dataset.name, seed, spec, episodes }));
  console.log(`${shots}-shot: ${eligible.length}/${labels} labels eligible, ${count} episodes -> ${file}`);

  // Open set: the same spec plus 5 labels with no support, on its own stream.
  const unknownWays = 5;
  const openRng = makeRng(seed * 1000 + 100 + shots);
  const open = Array.from({ length: count }, () => sampleOpenEpisode(items, spec, unknownWays, openRng));
  const openFile = `${outDir}${key}-open-5way-${shots}shot-seed${seed}.json`;
  writeFileSync(openFile, JSON.stringify({ dataset: dataset.name, seed, spec, unknownWays, episodes: open }));
  console.log(`${shots}-shot open set: +${unknownWays} unknown labels, ${count} episodes -> ${openFile}`);
}
