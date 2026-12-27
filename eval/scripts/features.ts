// Computes MFCC, chroma and YAMNet features for every clip of a dataset, with
// the same shared code the app uses: resample to 16 kHz, trim silence, then
// extract. Writes eval/out/<dataset>-<method>.{json,f32}.
//
// Usage: node scripts/features.ts --dataset esc50|speech|chords
import { mkdirSync, readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-wasm';
import { MODEL_DIR, fileHandler } from '../../web/scripts/node-model.ts';
import { CHROMA_DIM, chromaFeatures } from '../../web/src/chroma.ts';
import { MFCC_COEFFS, mfccFeatures } from '../../web/src/mfcc.ts';
import { resample } from '../../web/src/resample.ts';
import { trimSilence } from '../../web/src/trim.ts';
import { readWav } from '../../web/src/wav.ts';
import { YAMNET_EMBEDDING_DIM, YAMNET_SAMPLE_RATE, embed, loadYamnet } from '../../web/src/yamnet.ts';
import { getDataset } from '../src/datasets.ts';
import { saveFeatures } from '../src/features.ts';

const { values } = parseArgs({ options: { dataset: { type: 'string' } } });
const key = values.dataset ?? 'esc50';
const clips = getDataset(key).clips();
const outDir = new URL('../out/', import.meta.url).pathname;
mkdirSync(outDir, { recursive: true });

// WASM gives the same embeddings as the CPU backend, about 28x faster.
await tf.setBackend('wasm');
await tf.ready();
const model = await loadYamnet(fileHandler(MODEL_DIR));

const ids = clips.map((c) => c.id);
const mfcc = new Float32Array(clips.length * 2 * MFCC_COEFFS);
const chroma = new Float32Array(clips.length * CHROMA_DIM);
const yamnet = new Float32Array(clips.length * YAMNET_EMBEDDING_DIM);
let trimmedSeconds = 0;

const t0 = performance.now();
for (const [i, clip] of clips.entries()) {
  const audio = readWav(readFileSync(clip.path));
  const samples = trimSilence(resample(audio.samples, audio.sampleRate, YAMNET_SAMPLE_RATE));
  trimmedSeconds += samples.length / YAMNET_SAMPLE_RATE;
  mfcc.set(mfccFeatures(samples, YAMNET_SAMPLE_RATE), i * 2 * MFCC_COEFFS);
  chroma.set(chromaFeatures(samples, YAMNET_SAMPLE_RATE), i * CHROMA_DIM);
  yamnet.set((await embed(model, samples)).embedding, i * YAMNET_EMBEDDING_DIM);
  if ((i + 1) % 200 === 0) console.log(`${i + 1}/${clips.length} clips, ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}

saveFeatures(`${outDir}${key}-mfcc`, { method: 'mfcc', dim: 2 * MFCC_COEFFS, ids, data: mfcc });
saveFeatures(`${outDir}${key}-chroma`, { method: 'chroma', dim: CHROMA_DIM, ids, data: chroma });
saveFeatures(`${outDir}${key}-yamnet`, { method: 'yamnet', dim: YAMNET_EMBEDDING_DIM, ids, data: yamnet });
const seconds = ((performance.now() - t0) / 1000).toFixed(0);
console.log(`Done: ${clips.length} clips in ${seconds} s, mean length after trimming ${(trimmedSeconds / clips.length).toFixed(2)} s`);
