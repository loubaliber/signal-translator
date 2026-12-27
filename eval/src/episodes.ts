// Few-shot episode sampling with leakage control.
//
// An episode picks `ways` labels, then for each label `shots` support clips
// (the examples a user would teach) and `queries` query clips (what gets
// classified). Support and query clips of a label never share a `group`.
// The group is the leakage key: the source recording for ESC-50, the speaker
// for Speech Commands. Without it, a query can be a different cut of the
// same recording as a support clip, and accuracy comes out too high.
import { type Rng, shuffled } from './rng.ts';

export interface Item {
  id: string;
  label: string;
  /** Leakage key: clips sharing a group never go to both support and query. */
  group: string;
}

export interface EpisodeSpec {
  ways: number;
  shots: number;
  queries: number;
  /**
   * 'label' (default): a label's support and query never share a group.
   * 'episode': no group appears on both sides anywhere in the episode. Use it
   * when groups cut across labels (e.g. timbre in the chord set); otherwise a
   * query can sit next to another label's support clip from the same group,
   * and a method that matches the group scores below chance.
   */
  groupScope?: 'label' | 'episode';
}

export interface Episode {
  labels: string[];
  support: Item[];
  query: Item[];
}

/**
 * An episode plus `unknown` queries: clips from labels that have no support
 * clips, which a good matcher should answer with "none of these".
 */
export interface OpenEpisode extends Episode {
  unknownLabels: string[];
  unknown: Item[];
}

/** Groups items by label, then by group within each label. */
function index(items: readonly Item[]): Map<string, Map<string, Item[]>> {
  const byLabel = new Map<string, Map<string, Item[]>>();
  for (const item of items) {
    let groups = byLabel.get(item.label);
    if (!groups) byLabel.set(item.label, (groups = new Map()));
    const list = groups.get(item.group);
    if (list) list.push(item);
    else groups.set(item.group, [item]);
  }
  return byLabel;
}

/**
 * Splits one label's clips into support and query with no shared group.
 * Whole groups are dealt to support until it has `shots` clips; the rest of
 * the last group dealt is dropped, so no group is ever split across sides.
 * Returns undefined if the label can't fill both sides.
 */
function splitLabel(groups: Map<string, Item[]>, spec: EpisodeSpec, rng: Rng) {
  const order = shuffled([...groups.values()], rng).map((g) => shuffled(g, rng));
  const support: Item[] = [];
  let next = 0;
  while (support.length < spec.shots && next < order.length) {
    support.push(...order[next++].slice(0, spec.shots - support.length));
  }
  if (support.length < spec.shots) return undefined;
  const rest = shuffled(order.slice(next).flat(), rng);
  if (rest.length < spec.queries) return undefined;
  return { support, query: rest.slice(0, spec.queries) };
}

/** Labels that can fill `shots` support plus `queries` query clips with no shared group. */
export function eligibleLabels(items: readonly Item[], spec: EpisodeSpec): string[] {
  const out: string[] = [];
  for (const [label, groups] of index(items)) {
    // Worst case for support: it consumes groups whole, largest first.
    const sizes = [...groups.values()].map((g) => g.length).sort((a, b) => b - a);
    let used = 0;
    let taken = 0;
    while (taken < spec.shots && used < sizes.length) taken += sizes[used++];
    const left = sizes.slice(used).reduce((n, s) => n + s, 0);
    if (taken >= spec.shots && left >= spec.queries) out.push(label);
  }
  return out.sort();
}

/** Episode-wide split: support groups and query groups are disjoint sets. */
function sampleEpisodeScoped(byLabel: Map<string, Map<string, Item[]>>, labels: string[], spec: EpisodeSpec, rng: Rng): Episode | undefined {
  const allGroups = shuffled([...new Set(labels.flatMap((l) => [...byLabel.get(l)!.keys()]))], rng);
  const count = (l: string, groups: Set<string>) =>
    [...byLabel.get(l)!].filter(([g]) => groups.has(g)).reduce((n, [, list]) => n + list.length, 0);
  const supportGroups = new Set<string>();
  for (const g of allGroups) {
    if (labels.every((l) => count(l, supportGroups) >= spec.shots)) break;
    supportGroups.add(g);
  }
  const queryGroups = new Set(allGroups.filter((g) => !supportGroups.has(g)));
  if (!labels.every((l) => count(l, supportGroups) >= spec.shots && count(l, queryGroups) >= spec.queries)) return undefined;

  const support: Item[] = [];
  const query: Item[] = [];
  for (const l of labels) {
    const entries = [...byLabel.get(l)!];
    const pool = (groups: Set<string>) => shuffled(entries.filter(([g]) => groups.has(g)).flatMap(([, list]) => list), rng);
    support.push(...pool(supportGroups).slice(0, spec.shots));
    query.push(...pool(queryGroups).slice(0, spec.queries));
  }
  return { labels: labels.slice().sort(), support, query };
}

export function sampleEpisode(items: readonly Item[], spec: EpisodeSpec, rng: Rng): Episode {
  const byLabel = index(items);
  if (spec.groupScope === 'episode') {
    for (let attempt = 0; attempt < 50; attempt++) {
      const labels = shuffled(eligibleLabels(items, spec), rng).slice(0, spec.ways);
      if (labels.length < spec.ways) break;
      const episode = sampleEpisodeScoped(byLabel, labels, spec, rng);
      if (episode) return episode;
    }
    throw new Error('Could not find an episode with disjoint support and query groups');
  }
  const labels = shuffled(eligibleLabels(items, spec), rng).slice(0, spec.ways);
  if (labels.length < spec.ways) {
    throw new Error(`Only ${labels.length} labels can fill ${spec.shots} shots + ${spec.queries} queries; need ${spec.ways}`);
  }
  const support: Item[] = [];
  const query: Item[] = [];
  for (const label of labels) {
    const split = splitLabel(byLabel.get(label)!, spec, rng);
    if (!split) throw new Error(`Label ${label} could not be split`); // eligibleLabels rules this out
    support.push(...split.support);
    query.push(...split.query);
  }
  return { labels: labels.sort(), support, query };
}

export function sampleEpisodes(items: readonly Item[], spec: EpisodeSpec, count: number, rng: Rng): Episode[] {
  return Array.from({ length: count }, () => sampleEpisode(items, spec, rng));
}

/**
 * Samples an open-set episode: `spec.ways` known labels with support and
 * query clips, plus `unknownWays` other labels that contribute only query
 * clips. It samples one episode over all labels, so the same group rules
 * hold for unknown queries, then drops the support of the unknown labels.
 */
export function sampleOpenEpisode(items: readonly Item[], spec: EpisodeSpec, unknownWays: number, rng: Rng): OpenEpisode {
  const all = sampleEpisode(items, { ...spec, ways: spec.ways + unknownWays }, rng);
  const known = new Set(shuffled(all.labels, rng).slice(0, spec.ways));
  return {
    labels: all.labels.filter((l) => known.has(l)),
    support: all.support.filter((i) => known.has(i.label)),
    query: all.query.filter((i) => known.has(i.label)),
    unknownLabels: all.labels.filter((l) => !known.has(l)),
    unknown: all.query.filter((i) => !known.has(i.label)),
  };
}
