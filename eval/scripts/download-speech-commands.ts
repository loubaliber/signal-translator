// Downloads Speech Commands v0.02 (2.4 GB tar.gz) and keeps only the ten
// command words plus the split lists and license, in
// eval/data/speech_commands/. The archive is streamed through tar, so the
// full 2.4 GB is never written to disk; the kept part is about 1 GB.
// License: CC BY 4.0. The data folder is gitignored; never commit clips.
//
// Usage: node scripts/download-speech-commands.ts
import { spawn, execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, renameSync, rmSync } from 'node:fs';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { SPEECH_WORDS } from '../src/speech-commands.ts';

const URL_TGZ = 'http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz';
const dataDir = new URL('../data/', import.meta.url).pathname;
const target = `${dataDir}speech_commands`;

if (existsSync(`${target}/testing_list.txt`)) {
  console.log(`Speech Commands already at ${target}`);
  process.exit(0);
}
const tmp = `${dataDir}speech_commands-extract`;
rmSync(tmp, { recursive: true, force: true });
mkdirSync(tmp, { recursive: true });

// Archive members look like ./yes/0a7c2a8d_nohash_0.wav.
const members = [
  './testing_list.txt',
  './validation_list.txt',
  './LICENSE',
  './README.md',
  ...SPEECH_WORDS.map((w) => `./${w}/*`),
];
const gnu = !execFileSync('tar', ['--version'], { encoding: 'utf8' }).includes('bsdtar');
const args = ['-xzf', '-', '-C', tmp, ...(gnu ? ['--wildcards'] : []), ...members];

console.log(`Downloading ${URL_TGZ} (2.4 GB, streamed) …`);
const res = await fetch(URL_TGZ);
if (!res.ok || !res.body) throw new Error(`Download failed: HTTP ${res.status}`);
const tar = spawn('tar', args, { stdio: ['pipe', 'inherit', 'inherit'] });
const exited = new Promise<number>((resolve) => tar.on('close', (code) => resolve(code ?? 1)));
await pipeline(Readable.fromWeb(res.body), tar.stdin);
const code = await exited;
if (code !== 0) throw new Error(`tar exited with ${code}`);
if (!existsSync(`${tmp}/testing_list.txt`)) throw new Error('testing_list.txt missing after extraction');

renameSync(tmp, target);
console.log(`Done: ${target}`);
