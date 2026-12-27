// Computes MFCC and YAMNet features for every ESC-50 clip, with the same
// shared code the app uses: resample to 16 kHz, trim silence, then extract.
// Writes eval/out/esc50-{mfcc,yamnet}.{json,f32}.
//
// Usage: node scripts/features-esc50.ts
import { mkdirSync, readFileSync } from 'node:fs';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-wasm';
import { MODEL_DIR, fileHandler } from '../../web/scripts/node-model.ts';
import { MFCC_COEFFS, mfccFeatures } from '../../web/src/mfcc.ts';
import { resample } from '../../web/src/resample.ts';
import { trimSilence } from '../../web/src/trim.ts';
import { readWav } from '../../web/src/wav.ts';
import { YAMNET_EMBEDDING_DIM, YAMNET_SAMPLE_RATE, embed, loadYamnet } from '../../web/src/yamnet.ts';
import { parseEsc50Csv } from '../src/esc50.ts';
import { saveFeatures } from '../src/features.ts';

const root = new URL('../data/ESC-50/', import.meta.url).pathname;
const outDir = new URL('../out/', import.meta.url).pathname;
mkdirSync(outDir, { recursive: true });

const rows = parseEsc50Csv(readFileSync(`${root}meta/esc50.csv`, 'utf8'));

// WASM gives the same embeddings as the CPU backend, about 28x faster.
await tf.setBackend('wasm');
await tf.ready();
const model = await loadYamnet(fileHandler(MODEL_DIR));

const ids = rows.map((r) => r.filename);
const mfcc = new Float32Array(rows.length * 2 * MFCC_COEFFS);
const yamnet = new Float32Array(rows.length * YAMNET_EMBEDDING_DIM);
let trimmedSeconds = 0;

const t0 = performance.now();
for (const [i, row] of rows.entries()) {
  const audio = readWav(readFileSync(`${root}audio/${row.filename}`));
  const clip = trimSilence(resample(audio.samples, audio.sampleRate, YAMNET_SAMPLE_RATE));
  trimmedSeconds += clip.length / YAMNET_SAMPLE_RATE;
  mfcc.set(mfccFeatures(clip, YAMNET_SAMPLE_RATE), i * 2 * MFCC_COEFFS);
  yamnet.set((await embed(model, clip)).embedding, i * YAMNET_EMBEDDING_DIM);
  if ((i + 1) % 200 === 0) console.log(`${i + 1}/${rows.length} clips, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}

saveFeatures(`${outDir}esc50-mfcc`, { method: 'mfcc', dim: 2 * MFCC_COEFFS, ids, data: mfcc });
saveFeatures(`${outDir}esc50-yamnet`, { method: 'yamnet', dim: YAMNET_EMBEDDING_DIM, ids, data: yamnet });
console.log(`Done: ${rows.length} clips, mean length after trimming ${(trimmedSeconds / rows.length).toFixed(2)} s`);
