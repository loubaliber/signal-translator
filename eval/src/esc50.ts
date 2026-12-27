// ESC-50 metadata (https://github.com/karolpiczak/ESC-50).
// 2,000 five-second clips, 50 classes, 40 clips per class, from Freesound.
// Several clips can be cut from one Freesound recording (`src_file`); that is
// the leakage key. License: CC BY-NC 3.0, so clips are never committed here.
import type { Item } from './episodes.ts';

export interface Esc50Row {
  filename: string;
  fold: number;
  target: number;
  category: string;
  esc10: boolean;
  srcFile: string;
  take: string;
}

const HEADER = 'filename,fold,target,category,esc10,src_file,take';

export function parseEsc50Csv(text: string): Esc50Row[] {
  const lines = text.trim().split(/\r?\n/);
  if (lines[0].trim() !== HEADER) throw new Error(`Unexpected ESC-50 header: ${lines[0]}`);
  return lines.slice(1).map((line, i) => {
    const cells = line.split(',');
    if (cells.length !== 7) throw new Error(`Line ${i + 2}: expected 7 fields, got ${cells.length}`);
    const [filename, fold, target, category, esc10, srcFile, take] = cells;
    return {
      filename,
      fold: Number(fold),
      target: Number(target),
      category,
      esc10: esc10 === 'True',
      srcFile,
      take,
    };
  });
}

export function esc50Items(rows: readonly Esc50Row[]): Item[] {
  // Prefix with the category: src_file ids are only meaningful within a class.
  return rows.map((r) => ({ id: r.filename, label: r.category, group: `${r.category}/${r.srcFile}` }));
}
