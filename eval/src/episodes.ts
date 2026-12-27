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
}

export interface Episode {
  labels: string[];
  support: Item[];
  query: Item[];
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

export function sampleEpisode(items: readonly Item[], spec: EpisodeSpec, rng: Rng): Episode {
  const byLabel = index(items);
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
