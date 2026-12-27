// Feature files: one Float32 matrix per method, rows in the order of `ids`.
import { readFileSync, writeFileSync } from 'node:fs';

export interface FeatureSet {
  method: string;
  dim: number;
  ids: string[];
  data: Float32Array;
}

export function saveFeatures(prefix: string, set: FeatureSet): void {
  writeFileSync(`${prefix}.json`, JSON.stringify({ method: set.method, dim: set.dim, ids: set.ids }));
  writeFileSync(`${prefix}.f32`, new Uint8Array(set.data.buffer, set.data.byteOffset, set.data.byteLength));
}

export function loadFeatures(prefix: string): FeatureSet {
  const meta = JSON.parse(readFileSync(`${prefix}.json`, 'utf8'));
  const bytes = readFileSync(`${prefix}.f32`);
  const data = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  if (data.length !== meta.ids.length * meta.dim) throw new Error(`${prefix}: size mismatch`);
  return { ...meta, data };
}

/** Lookup from id to that row's vector. */
export function rowLookup(set: FeatureSet): (id: string) => Float32Array {
  const index = new Map(set.ids.map((id, i) => [id, i]));
  return (id) => {
    const i = index.get(id);
    if (i === undefined) throw new Error(`No ${set.method} features for ${id}`);
    return set.data.subarray(i * set.dim, (i + 1) * set.dim);
  };
}

/**
 * Z-scores every dimension using statistics over all rows. Uses no labels, so
 * it doesn't leak answers, but it does see the whole dataset; the app will
 * need fixed constants instead. Without it, cosine on raw MFCCs is dominated
 * by the first coefficient (overall loudness).
 */
export function standardize(set: FeatureSet): FeatureSet {
  const { dim, data } = set;
  const rows = data.length / dim;
  const out = new Float32Array(data.length);
  for (let d = 0; d < dim; d++) {
    let sum = 0;
    for (let r = 0; r < rows; r++) sum += data[r * dim + d];
    const mean = sum / rows;
    let sq = 0;
    for (let r = 0; r < rows; r++) sq += (data[r * dim + d] - mean) ** 2;
    const std = Math.sqrt(sq / rows) || 1;
    for (let r = 0; r < rows; r++) out[r * dim + d] = (data[r * dim + d] - mean) / std;
  }
  return { ...set, method: `${set.method}-z`, data: out };
}
