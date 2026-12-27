// Scores MFCC and YAMNet on the sampled ESC-50 episodes and writes
// eval/results/esc50.md and esc50.json.
//
// Usage: node scripts/score-esc50.ts [--seed 1]
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import type { Episode, EpisodeSpec } from '../src/episodes.ts';
import { type FeatureSet, loadFeatures, rowLookup, standardize } from '../src/features.ts';
import { episodeAccuracy, meanCI95 } from '../src/stats.ts';

const { values } = parseArgs({ options: { seed: { type: 'string', default: '1' } } });
const outDir = new URL('../out/', import.meta.url).pathname;
const resultsDir = new URL('../results/', import.meta.url).pathname;
mkdirSync(resultsDir, { recursive: true });

const methods: { name: string; set: FeatureSet }[] = [
  { name: 'MFCC (26-d, z-scored)', set: standardize(loadFeatures(`${outDir}esc50-mfcc`)) },
  { name: 'YAMNet (1024-d)', set: loadFeatures(`${outDir}esc50-yamnet`) },
];

const results: { method: string; shots: number; episodes: number; mean: number; ci95: number }[] = [];
for (const shots of [1, 3, 5]) {
  const file = `${outDir}esc50-5way-${shots}shot-seed${values.seed}.json`;
  const { spec, episodes } = JSON.parse(readFileSync(file, 'utf8')) as { spec: EpisodeSpec; episodes: Episode[] };
  for (const { name, set } of methods) {
    const features = rowLookup(set);
    const accs = episodes.map((ep) => episodeAccuracy(ep, features));
    const { mean, half } = meanCI95(accs);
    results.push({ method: name, shots: spec.shots, episodes: episodes.length, mean, ci95: half });
  }
}

const pct = (x: number) => (100 * x).toFixed(1);
const lines = [
  '# ESC-50 few-shot results',
  '',
  `5-way episodes, 5 queries per class, ${results[0].episodes} episodes per setting, seed ${values.seed}.`,
  'Nearest neighbor by cosine similarity (k = 1). Support and query clips never share a source recording.',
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
  'Caveat: YAMNet was trained on AudioSet, which covers most ESC-50 sound types,',
  'so its scores here are not truly "new sounds."',
  '',
];
writeFileSync(`${resultsDir}esc50.md`, lines.join('\n'));
writeFileSync(`${resultsDir}esc50.json`, `${JSON.stringify(results, null, 2)}\n`);
console.log(lines.join('\n'));
