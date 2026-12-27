// Loads the self-hosted TF.js graph model from disk in Node. Plain
// @tensorflow/tfjs has no file:// loader, and tfjs-node is not used.
import { readFileSync } from 'node:fs';
import type * as tf from '@tensorflow/tfjs';

export const MODEL_DIR = new URL('../public/models/yamnet/', import.meta.url);

/** Loads a TF.js graph model from local files; plain @tensorflow/tfjs has no file:// loader. */
export function fileHandler(dir: URL): tf.io.IOHandler {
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

