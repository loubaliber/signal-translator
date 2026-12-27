// Taught examples live in this browser's localStorage and nowhere else.
// Export and import use the same JSON shape, so a set can be moved or shared.
import { METHODS } from './features.ts';
import type { Example } from './matcher.ts';

const KEY = 'rocky-translator/examples';
export const FORMAT = 'rocky-translator-examples';
export const FORMAT_VERSION = 1;

export interface ExampleFile {
  format: typeof FORMAT;
  version: number;
  examples: Example[];
}

export function toFile(examples: readonly Example[]): ExampleFile {
  return { format: FORMAT, version: FORMAT_VERSION, examples: examples.slice() };
}

/** Validates parsed JSON from an export; throws with a readable reason. */
export function fromFile(data: unknown, dims: Record<string, number>): Example[] {
  const file = data as Partial<ExampleFile>;
  if (file?.format !== FORMAT) throw new Error('Not a Rocky Translator export');
  if (file.version !== FORMAT_VERSION) throw new Error(`Unsupported export version ${file.version}`);
  if (!Array.isArray(file.examples)) throw new Error('Export has no examples');
  return file.examples.map((ex, i) => {
    if (typeof ex?.label !== 'string' || !ex.label.trim()) throw new Error(`Example ${i + 1} has no label`);
    for (const m of METHODS) {
      const v = ex.features?.[m];
      if (!Array.isArray(v) || v.length !== dims[m] || !v.every(Number.isFinite)) {
        throw new Error(`Example ${i + 1} has bad ${m} features`);
      }
    }
    return {
      id: typeof ex.id === 'string' ? ex.id : crypto.randomUUID(),
      label: ex.label.trim(),
      features: ex.features,
      addedAt: typeof ex.addedAt === 'string' ? ex.addedAt : new Date().toISOString(),
    };
  });
}

export function loadExamples(dims: Record<string, number>): Example[] {
  const raw = localStorage.getItem(KEY);
  if (!raw) return [];
  try {
    return fromFile(JSON.parse(raw), dims);
  } catch (err) {
    console.warn('Ignoring stored examples:', err);
    return [];
  }
}

export function saveExamples(examples: readonly Example[]): void {
  localStorage.setItem(KEY, JSON.stringify(toFile(examples)));
}
