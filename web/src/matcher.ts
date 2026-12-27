// Few-shot matching: compare a new sound with every taught example and pick
// the label of the closest one (cosine similarity, k = 1), or "none of these"
// if even the closest is not close enough.
import type { Method } from './features.ts';

export interface Example {
  id: string;
  label: string;
  features: Record<Method, number[]>;
  /** ISO time the example was taught. */
  addedAt: string;
}

/** Constants measured by eval/scripts/calibrate.ts. */
export interface Calibration {
  /** Fixed z-score constants for MFCC (from ESC-50), so one example doesn't need a dataset. */
  mfcc: { mean: number[]; std: number[] };
  /** Default "none of these" cutoff per method, and what it gave in the evaluation. */
  thresholds: Record<Method, { threshold: number; knownAccepted: number; unknownRejected: number; dataset: string }>;
}

export interface LabelScore {
  label: string;
  /** Similarity of the closest example of this label. */
  similarity: number;
}

export interface Match {
  /** The winning label, or null for "none of these" (or nothing taught yet). */
  label: string | null;
  /** Every taught label, closest first. */
  ranking: LabelScore[];
  /** Best similarity minus the runner-up label's; bigger means less doubt. */
  margin: number;
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

/** Puts a raw feature vector in the space matching happens in (z-scored for MFCC). */
export function prepare(method: Method, vector: ArrayLike<number>, calibration: Calibration): number[] {
  const out = Array.from(vector);
  if (method !== 'mfcc') return out;
  const { mean, std } = calibration.mfcc;
  return out.map((x, i) => (x - mean[i]) / (std[i] || 1));
}

export function classify(
  examples: readonly Example[],
  query: Record<Method, ArrayLike<number>>,
  method: Method,
  threshold: number,
  calibration: Calibration,
): Match {
  const q = prepare(method, query[method], calibration);
  const best = new Map<string, number>();
  for (const ex of examples) {
    const sim = cosine(q, prepare(method, ex.features[method], calibration));
    if (sim > (best.get(ex.label) ?? -Infinity)) best.set(ex.label, sim);
  }
  const ranking = [...best].map(([label, similarity]) => ({ label, similarity })).sort((a, b) => b.similarity - a.similarity);
  if (ranking.length === 0) return { label: null, ranking, margin: 0 };
  const margin = ranking.length > 1 ? ranking[0].similarity - ranking[1].similarity : 1;
  return { label: ranking[0].similarity >= threshold ? ranking[0].label : null, ranking, margin };
}
