// Runs YAMNet on a WAV file in Node, using the same src/yamnet.ts as the
// browser. This is the start of the Node evaluation path.
//
// Usage: node scripts/embed-node.ts [path/to/16k-mono.wav]
import { readFileSync } from 'node:fs';
import * as tf from '@tensorflow/tfjs';
import { readWav } from '../src/wav.ts';
import { YAMNET_SAMPLE_RATE, embed, l2Norm, loadYamnet } from '../src/yamnet.ts';
import { MODEL_DIR, fileHandler } from './node-model.ts';

const modelDir = MODEL_DIR;
const wavPath = process.argv[2] ?? new URL('../public/samples/a-minor-chord.wav', import.meta.url).pathname;

await tf.setBackend('cpu');
const audio = readWav(readFileSync(wavPath));
if (audio.sampleRate !== YAMNET_SAMPLE_RATE) {
  throw new Error(`Expected ${YAMNET_SAMPLE_RATE} Hz audio, got ${audio.sampleRate} Hz (resampling in Node is not built yet)`);
}

let t0 = performance.now();
const model = await loadYamnet(fileHandler(modelDir));
const loadMs = performance.now() - t0;
t0 = performance.now();
const result = await embed(model, audio.samples);
const inferMs = performance.now() - t0;

console.log(JSON.stringify({
  runtime: `node ${process.version}, tfjs ${tf.version.tfjs}, backend ${tf.getBackend()}`,
  file: wavPath,
  seconds: audio.samples.length / audio.sampleRate,
  loadMs: Math.round(loadMs),
  inferMs: Math.round(inferMs),
  frames: result.frames,
  dim: result.embedding.length,
  norm: Number(l2Norm(result.embedding).toFixed(4)),
  topClass: result.topClass,
  topScore: Number(result.topScore.toFixed(4)),
  first8: Array.from(result.embedding.slice(0, 8), (x) => Number(x.toFixed(4))),
}, null, 2));
