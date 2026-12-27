// Episode scoring and confidence intervals.
import type { Episode } from './episodes.ts';

export type Vector = Float32Array | number[];

export function cosine(a: Vector, b: Vector): number {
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

/** Fraction of an episode's queries whose nearest support clip (cosine, k = 1) has the right label. */
export function episodeAccuracy(episode: Episode, features: (id: string) => Vector): number {
  const support = episode.support.map((s) => ({ label: s.label, v: features(s.id) }));
  let correct = 0;
  for (const q of episode.query) {
    const v = features(q.id);
    let best = -Infinity;
    let bestLabel = '';
    for (const s of support) {
      const sim = cosine(v, s.v);
      if (sim > best) [best, bestLabel] = [sim, s.label];
    }
    if (bestLabel === q.label) correct++;
  }
  return correct / episode.query.length;
}

/** Mean with a normal-approximation 95% confidence interval over episodes. */
export function meanCI95(values: readonly number[]): { mean: number; half: number } {
  const n = values.length;
  const mean = values.reduce((s, x) => s + x, 0) / n;
  if (n < 2) return { mean, half: NaN };
  const variance = values.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1);
  return { mean, half: 1.96 * Math.sqrt(variance / n) };
}
