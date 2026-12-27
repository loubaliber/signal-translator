// Scores MFCC, chroma and YAMNet on a dataset's sampled episodes and writes
// eval/results/<dataset>.md and <dataset>.json.
//
// Usage: node scripts/score.ts --dataset esc50|speech|chords [--seed 1]
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { getDataset } from '../src/datasets.ts';
import type { Episode, EpisodeSpec } from '../src/episodes.ts';
import { type FeatureSet, loadFeatures, rowLookup, standardize } from '../src/features.ts';
import { episodeAccuracy, meanCI95 } from '../src/stats.ts';

const { values } = parseArgs({ options: { dataset: { type: 'string' }, seed: { type: 'string', default: '1' } } });
const key = values.dataset ?? 'esc50';
const dataset = getDataset(key);
const outDir = new URL('../out/', import.meta.url).pathname;
const resultsDir = new URL('../results/', import.meta.url).pathname;
mkdirSync(resultsDir, { recursive: true });

const methods: { name: string; set: FeatureSet }[] = [
  { name: 'MFCC (26-d, z-scored)', set: standardize(loadFeatures(`${outDir}${key}-mfcc`)) },
  { name: 'Chroma (12-d)', set: loadFeatures(`${outDir}${key}-chroma`) },
  { name: 'YAMNet (1024-d)', set: loadFeatures(`${outDir}${key}-yamnet`) },
];

const results: { method: string; shots: number; episodes: number; mean: number; ci95: number }[] = [];
for (const shots of [1, 3, 5]) {
  const file = `${outDir}${key}-5way-${shots}shot-seed${values.seed}.json`;
  const { spec, episodes } = JSON.parse(readFileSync(file, 'utf8')) as { spec: EpisodeSpec; episodes: Episode[] };
  for (const { name, set } of methods) {
    const features = rowLookup(set);
    const { mean, half } = meanCI95(episodes.map((ep) => episodeAccuracy(ep, features)));
    results.push({ method: name, shots: spec.shots, episodes: episodes.length, mean, ci95: half });
  }
}

const pct = (x: number) => (100 * x).toFixed(1);
const notes: Record<string, string[]> = {
  esc50: ['YAMNet was trained on AudioSet, which covers most ESC-50 sound types,', 'so its scores here are not truly "new sounds."'],
  speech: [
    'Ten command words (yes, no, up, down, left, right, on, off, stop, go) from the',
    'official test split, about 250 speakers. Support and query come from different',
    'people, so a method must recognize the word, not the voice.',
  ],
  chords: [
    '24 labels: 12 roots x major/minor, 6 timbres (sine, saw, square, organ, pluck,',
    'e-piano). Each episode teaches with some timbres and tests on the others, so a',
    'method must recognize the chord, not the instrument. Octave, inversion, detune,',
    'length and noise vary per clip.',
  ],
};
const lines = [
  `# ${dataset.name}: few-shot results`,
  '',
  `5-way episodes, 5 queries per label, ${results[0].episodes} episodes per setting, seed ${values.seed}.`,
  `Nearest neighbor by cosine similarity (k = 1). Support and query never share a ${dataset.groupBy}${dataset.groupScope === 'episode' ? ' anywhere in an episode' : ''}.`,
  'Mean accuracy with 95% confidence interval. Chance is 20%.',
  '',
  '| Method | 1-shot | 3-shot | 5-shot |',
  '|---|---|---|---|',
  ...methods.map(({ name }) => {
    const cells = [1, 3, 5].map((s) => {
      const r = results.find((x) => x.method === name && x.shots === s)!;
      return `${pct(r.mean)}% ± ${pct(r.ci95)}`;
    });
    return `| ${name} | ${cells.join(' | ')} |`;
  }),
  '',
  ...(notes[key] ?? []),
  '',
];
writeFileSync(`${resultsDir}${key}.md`, lines.join('\n'));
writeFileSync(`${resultsDir}${key}.json`, `${JSON.stringify(results, null, 2)}\n`);
console.log(lines.join('\n'));
