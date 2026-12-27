// Runs YAMNet on a WAV file in Node, using the same src/yamnet.ts as the
// browser. This is the start of the Node evaluation path.
//
// Usage: node scripts/embed-node.ts [path/to/16k-mono.wav]
import { readFileSync } from 'node:fs';
import * as tf from '@tensorflow/tfjs';
import { readWav } from '../src/wav.ts';
import { YAMNET_SAMPLE_RATE, embed, l2Norm, loadYamnet } from '../src/yamnet.ts';

const modelDir = new URL('../public/models/yamnet/', import.meta.url);
const wavPath = process.argv[2] ?? new URL('../public/samples/a-minor-chord.wav', import.meta.url).pathname;

/** Loads a TF.js graph model from local files; plain @tensorflow/tfjs has no file:// loader. */
function fileHandler(dir: URL): tf.io.IOHandler {
  return {
    async load() {
      const json = JSON.parse(readFileSync(new URL('model.json', dir), 'utf8'));
      const specs: tf.io.WeightsManifestEntry[] = [];
      const parts: Uint8Array[] = [];
      for (const group of json.weightsManifest) {
        specs.push(...group.weights);
        for (const p of group.paths) parts.push(readFileSync(new URL(p, dir)));
      }
      const total = parts.reduce((n, p) => n + p.byteLength, 0);
      const weightData = new Uint8Array(total);
      let offset = 0;
      for (const p of parts) {
        weightData.set(p, offset);
        offset += p.byteLength;
      }
      return {
        modelTopology: json.modelTopology,
        format: json.format,
        generatedBy: json.generatedBy,
        convertedBy: json.convertedBy,
        signature: json.signature,
        userDefinedMetadata: json.userDefinedMetadata,
        weightSpecs: specs,
        weightData: weightData.buffer,
      };
    },
  };
}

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
