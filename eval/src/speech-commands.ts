// Google Speech Commands v0.02 (https://arxiv.org/abs/1804.03209).
// One-second clips of single spoken words, CC BY 4.0. We use the ten
// standard command words and only the official test split (`testing_list.txt`):
// about 4,000 clips from about 250 speakers, enough for few-shot episodes.
//
// File names are `<word>/<speaker>_nohash_<n>.wav`. The speaker id is the
// leakage key: the same person saying a word twice is far easier to match
// than two different people.
import type { Item } from './episodes.ts';

export const SPEECH_WORDS = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go'] as const;

/** Extracts the speaker id from `<speaker>_nohash_<n>.wav`. */
export function speakerOf(filename: string): string {
  const base = filename.slice(filename.lastIndexOf('/') + 1);
  const match = /^([0-9a-f]+)_nohash_\d+\.wav$/.exec(base);
  if (!match) throw new Error(`Unexpected Speech Commands file name: ${filename}`);
  return match[1];
}

/** Turns lines of `testing_list.txt` (`<word>/<file>.wav`) into items for the ten command words. */
export function speechCommandsItems(listText: string, words: readonly string[] = SPEECH_WORDS): Item[] {
  const keep = new Set(words);
  const items: Item[] = [];
  for (const raw of listText.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const slash = line.indexOf('/');
    if (slash < 0) throw new Error(`Unexpected list line: ${line}`);
    const word = line.slice(0, slash);
    if (!keep.has(word)) continue;
    items.push({ id: line, label: word, group: speakerOf(line) });
  }
  return items;
}
