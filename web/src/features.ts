// One place that turns 16 kHz audio into every feature the app can match on.
// The evaluation calls this too, so its numbers come from the same code path.
import type { GraphModel } from '@tensorflow/tfjs';
import { chromaFeatures } from './chroma.ts';
import { mfccFeatures } from './mfcc.ts';
import { trimSilence } from './trim.ts';
import { YAMNET_SAMPLE_RATE, embed } from './yamnet.ts';

export const METHODS = ['yamnet', 'chroma', 'mfcc'] as const;
export type Method = (typeof METHODS)[number];

export type Features = Record<Method, Float32Array>;

/** Trims silence from 16 kHz mono audio, then computes MFCC, chroma and YAMNet features. */
export async function extractFeatures(model: GraphModel, samples16k: Float32Array): Promise<{ features: Features; trimmed: Float32Array }> {
  const trimmed = trimSilence(samples16k);
  // Order matters only for speed, not results (see meyda-config.ts).
  const mfcc = mfccFeatures(trimmed, YAMNET_SAMPLE_RATE);
  const chroma = chromaFeatures(trimmed, YAMNET_SAMPLE_RATE);
  const yamnet = (await embed(model, trimmed)).embedding;
  return { features: { mfcc, chroma, yamnet }, trimmed };
}
