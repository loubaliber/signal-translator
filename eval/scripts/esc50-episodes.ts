// Samples ESC-50 few-shot episodes and writes them to eval/out/.
// Needs only the metadata CSV, not the audio.
//
// Usage: node scripts/esc50-episodes.ts [--episodes 600] [--seed 1]
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { eligibleLabels, sampleEpisodes } from '../src/episodes.ts';
import { esc50Items, parseEsc50Csv } from '../src/esc50.ts';
import { makeRng } from '../src/rng.ts';

const { values } = parseArgs({
  options: {
    episodes: { type: 'string', default: '600' },
    seed: { type: 'string', default: '1' },
    csv: { type: 'string', default: new URL('../data/ESC-50/meta/esc50.csv', import.meta.url).pathname },
  },
});
const count = Number(values.episodes);
const seed = Number(values.seed);

const rows = parseEsc50Csv(readFileSync(values.csv, 'utf8'));
const items = esc50Items(rows);
const groups = new Set(items.map((i) => i.group)).size;
console.log(`ESC-50: ${items.length} clips, ${new Set(items.map((i) => i.label)).size} classes, ${groups} source recordings`);

const outDir = new URL('../out/', import.meta.url).pathname;
mkdirSync(outDir, { recursive: true });

for (const shots of [1, 3, 5]) {
  const spec = { ways: 5, shots, queries: 5 };
  const eligible = eligibleLabels(items, spec);
  // A separate stream per shot count, so changing one setting doesn't reshuffle the others.
  const episodes = sampleEpisodes(items, spec, count, makeRng(seed * 1000 + shots));
  const file = `${outDir}esc50-5way-${shots}shot-seed${seed}.json`;
  writeFileSync(file, JSON.stringify({ dataset: 'ESC-50', seed, spec, episodes }, null, 0));
  console.log(`${shots}-shot: ${eligible.length}/50 classes eligible, ${count} episodes -> ${file}`);
}
