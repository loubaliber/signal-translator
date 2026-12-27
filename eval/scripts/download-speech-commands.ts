// Downloads Speech Commands v0.02 (2.4 GB tar.gz) and keeps only the ten
// command words plus the split lists and license, in
// eval/data/speech_commands/ (about 1 GB). The archive is downloaded with
// curl, which resumes after a dropped connection, then deleted after
// extraction. License: CC BY 4.0. The data folder is gitignored; never commit
// clips.
//
// Usage: node scripts/download-speech-commands.ts
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, renameSync, rmSync, statSync } from 'node:fs';
import { SPEECH_WORDS } from '../src/speech-commands.ts';

const URL_TGZ = 'http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz';
const EXPECTED_BYTES = 2428923189;
const dataDir = new URL('../data/', import.meta.url).pathname;
const target = `${dataDir}speech_commands`;
const archive = `${dataDir}speech_commands_v0.02.tar.gz`;

if (existsSync(`${target}/testing_list.txt`)) {
  console.log(`Speech Commands already at ${target}`);
  process.exit(0);
}
mkdirSync(dataDir, { recursive: true });

const size = () => (existsSync(archive) ? statSync(archive).size : 0);
for (let attempt = 1; size() < EXPECTED_BYTES; attempt++) {
  if (attempt > 30) throw new Error('Download kept failing; run the script again to resume');
  console.log(`Downloading ${URL_TGZ} (attempt ${attempt}, ${(size() / 1e9).toFixed(2)} of 2.43 GB) …`);
  try {
    // -C - resumes from the end of the partial file.
    execFileSync('curl', ['-L', '--fail', '-sS', '-C', '-', '-o', archive, URL_TGZ], { stdio: 'inherit' });
  } catch {
    console.log('Connection dropped; resuming in 10 s.');
    execFileSync('sleep', ['10']);
  }
}
if (size() !== EXPECTED_BYTES) throw new Error(`Archive is ${size()} bytes, expected ${EXPECTED_BYTES}`);

console.log('Extracting the ten command words …');
const tmp = `${dataDir}speech_commands-extract`;
rmSync(tmp, { recursive: true, force: true });
mkdirSync(tmp, { recursive: true });
// Archive members look like ./yes/0a7c2a8d_nohash_0.wav.
const members = ['./testing_list.txt', './validation_list.txt', './LICENSE', './README.md', ...SPEECH_WORDS.map((w) => `./${w}/*`)];
const gnu = !execFileSync('tar', ['--version'], { encoding: 'utf8' }).includes('bsdtar');
execFileSync('tar', ['-xzf', archive, '-C', tmp, ...(gnu ? ['--wildcards'] : []), ...members], { stdio: 'inherit' });
if (!existsSync(`${tmp}/testing_list.txt`)) throw new Error('testing_list.txt missing after extraction');

renameSync(tmp, target);
rmSync(archive);
console.log(`Done: ${target}`);
