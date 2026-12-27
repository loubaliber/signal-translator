// Episode scoring and confidence intervals.
import type { Episode, OpenEpisode } from './episodes.ts';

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

/** Similarity of `v` to its nearest support clip (cosine, k = 1). */
export function nearest(v: Vector, support: readonly Vector[]): number {
  let best = -Infinity;
  for (const s of support) best = Math.max(best, cosine(v, s));
  return best;
}

/**
 * Area under the ROC curve: the chance that a random positive scores above a
 * random negative, counting ties as half. 0.5 is chance, 1 is perfect.
 */
export function auroc(positives: readonly number[], negatives: readonly number[]): number {
  let wins = 0;
  for (const p of positives) for (const n of negatives) wins += p > n ? 1 : p === n ? 0.5 : 0;
  return wins / (positives.length * negatives.length);
}

/**
 * Open-set score for one episode: how well the nearest-support similarity
 * separates known queries (their label has support clips) from unknown ones.
 * This is threshold-free: it says whether any "none of these" cutoff can work,
 * not which cutoff to use.
 */
export function episodeOpenSetAuroc(episode: OpenEpisode, features: (id: string) => Vector): number {
  const support = episode.support.map((s) => features(s.id));
  const score = (items: Episode['query']) => items.map((q) => nearest(features(q.id), support));
  return auroc(score(episode.query), score(episode.unknown));
}

/** Mean with a normal-approximation 95% confidence interval over episodes. */
export function meanCI95(values: readonly number[]): { mean: number; half: number } {
  const n = values.length;
  const mean = values.reduce((s, x) => s + x, 0) / n;
  if (n < 2) return { mean, half: NaN };
  const variance = values.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1);
  return { mean, half: 1.96 * Math.sqrt(variance / n) };
}
