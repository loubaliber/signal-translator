import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sampleEpisodes } from '../src/episodes.ts';
import { makeRng } from '../src/rng.ts';
import { SPEECH_WORDS, speakerOf, speechCommandsItems } from '../src/speech-commands.ts';

test('speaker id comes from the file name', () => {
  assert.equal(speakerOf('yes/0a7c2a8d_nohash_0.wav'), '0a7c2a8d');
  assert.equal(speakerOf('c1d39ce8_nohash_12.wav'), 'c1d39ce8');
  assert.throws(() => speakerOf('yes/noise.wav'));
});

test('test list keeps only the ten command words', () => {
  const list = ['yes/aaaa0001_nohash_0.wav', 'eight/aaaa0001_nohash_0.wav', '', 'stop/bbbb0002_nohash_1.wav'].join('\n');
  const items = speechCommandsItems(list);
  assert.deepEqual(
    items.map((i) => [i.id, i.label, i.group]),
    [
      ['yes/aaaa0001_nohash_0.wav', 'yes', 'aaaa0001'],
      ['stop/bbbb0002_nohash_1.wav', 'stop', 'bbbb0002'],
    ],
  );
});

test('speakers never appear on both sides of an episode', () => {
  // 30 speakers; each says each word twice.
  const lines: string[] = [];
  for (let s = 0; s < 30; s++)
    for (const w of SPEECH_WORDS)
      for (let n = 0; n < 2; n++) lines.push(`${w}/${s.toString(16).padStart(8, '0')}_nohash_${n}.wav`);
  const items = speechCommandsItems(lines.join('\n'));
  for (const shots of [1, 5]) {
    for (const ep of sampleEpisodes(items, { ways: 5, shots, queries: 5, groupScope: 'episode' }, 100, makeRng(3))) {
      const supportSpeakers = new Set(ep.support.map((i) => i.group));
      assert.ok(ep.query.every((q) => !supportSpeakers.has(q.group)));
    }
  }
});
