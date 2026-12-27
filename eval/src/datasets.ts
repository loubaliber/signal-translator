// Dataset registry: where each dataset lives and how its clips map to
// few-shot items (label + leakage group).
import { readFileSync } from 'node:fs';
import type { Item } from './episodes.ts';
import { esc50Items, parseEsc50Csv } from './esc50.ts';
import { speechCommandsItems } from './speech-commands.ts';

export interface Clip extends Item {
  /** Absolute path of the WAV file. */
  path: string;
}

export interface Dataset {
  name: string;
  /** What the leakage group is, for reports. */
  groupBy: string;
  /** See EpisodeSpec.groupScope. */
  groupScope: 'label' | 'episode';
  clips(): Clip[];
}

const dataDir = new URL('../data/', import.meta.url).pathname;

export function parseChordsCsv(text: string): { filename: string; label: string; timbre: string }[] {
  const [header, ...lines] = text.trim().split(/\r?\n/);
  if (!header.startsWith('filename,label,timbre,')) throw new Error(`Unexpected chords header: ${header}`);
  return lines.map((line) => {
    const [filename, label, timbre] = line.split(',');
    return { filename, label, timbre };
  });
}

export const DATASETS: Record<string, Dataset> = {
  esc50: {
    name: 'ESC-50',
    groupBy: 'source recording',
    groupScope: 'label',
    clips() {
      const root = `${dataDir}ESC-50/`;
      const rows = parseEsc50Csv(readFileSync(`${root}meta/esc50.csv`, 'utf8'));
      return esc50Items(rows).map((item) => ({ ...item, path: `${root}audio/${item.id}` }));
    },
  },
  speech: {
    name: 'Speech Commands (10 words, test split)',
    groupBy: 'speaker',
    // Speakers say several words, so keep each speaker on one side of the
    // whole episode, as with timbre in the chord set.
    groupScope: 'episode',
    clips() {
      const root = `${dataDir}speech_commands/`;
      return speechCommandsItems(readFileSync(`${root}testing_list.txt`, 'utf8')).map((item) => ({
        ...item,
        path: `${root}${item.id}`,
      }));
    },
  },
  chords: {
    name: 'Generated chords',
    groupBy: 'timbre',
    groupScope: 'episode',
    clips() {
      const root = `${dataDir}chords/`;
      return parseChordsCsv(readFileSync(`${root}meta/chords.csv`, 'utf8')).map((r) => ({
        id: r.filename,
        label: r.label,
        group: r.timbre,
        path: `${root}audio/${r.filename}`,
      }));
    },
  },
};

export function getDataset(key: string): Dataset {
  const dataset = DATASETS[key];
  if (!dataset) throw new Error(`Unknown dataset "${key}"; choose from ${Object.keys(DATASETS).join(', ')}`);
  return dataset;
}
