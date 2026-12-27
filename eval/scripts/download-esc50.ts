// Downloads ESC-50 (about 600 MB zip) into eval/data/ESC-50/.
// License: CC BY-NC 3.0. The data folder is gitignored; never commit clips.
//
// Usage: node scripts/download-esc50.ts
import { execFileSync } from 'node:child_process';
import { createWriteStream, existsSync, mkdirSync, renameSync, rmSync } from 'node:fs';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

const URL_ZIP = 'https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip';
const dataDir = new URL('../data/', import.meta.url).pathname;
const target = `${dataDir}ESC-50`;
const zipPath = `${dataDir}esc50.zip`;

if (existsSync(`${target}/meta/esc50.csv`)) {
  console.log(`ESC-50 already at ${target}`);
  process.exit(0);
}
mkdirSync(dataDir, { recursive: true });

console.log(`Downloading ${URL_ZIP} …`);
const res = await fetch(URL_ZIP);
if (!res.ok || !res.body) throw new Error(`Download failed: HTTP ${res.status}`);
await pipeline(Readable.fromWeb(res.body), createWriteStream(zipPath));

console.log('Extracting …');
const tmp = `${dataDir}esc50-extract`;
rmSync(tmp, { recursive: true, force: true });
execFileSync('unzip', ['-q', zipPath, '-d', tmp]);
renameSync(`${tmp}/ESC-50-master`, target);
rmSync(tmp, { recursive: true, force: true });
rmSync(zipPath);
console.log(`Done: ${target}`);
