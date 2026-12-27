// YAMNet wrapper shared by the browser app and the Node evaluation scripts.
// Keeping one copy of this code means browser and eval numbers come from the
// same feature pipeline.
import * as tf from '@tensorflow/tfjs';

/** YAMNet expects mono float32 audio in [-1, 1] at 16 kHz. */
export const YAMNET_SAMPLE_RATE = 16000;
export const YAMNET_EMBEDDING_DIM = 1024;

export interface YamnetResult {
  /** Mean of the per-frame 1024-d embeddings (frames are 0.96 s, hop 0.48 s). */
  embedding: Float32Array;
  /** Number of frames YAMNet produced for the clip. */
  frames: number;
  /** Index of the AudioSet class with the highest mean score. */
  topClass: number;
  topScore: number;
}

export async function loadYamnet(source: string | tf.io.IOHandler): Promise<tf.GraphModel> {
  return tf.loadGraphModel(source);
}

export async function embed(model: tf.GraphModel, waveform: Float32Array): Promise<YamnetResult> {
  const input = tf.tensor1d(waveform);
  // Outputs per the model signature: scores [N, 521], embeddings [N, 1024],
  // log-mel spectrogram [M, 64].
  // The graph has no control flow, so the synchronous execute() works.
  const outputs = model.execute(input, ['Identity:0', 'Identity_1:0']) as tf.Tensor[];
  const [scores, embeddings] = outputs;
  const meanEmbedding = embeddings.mean(0);
  const meanScores = scores.mean(0);
  const topIndex = meanScores.argMax();

  const result: YamnetResult = {
    embedding: (await meanEmbedding.data()) as Float32Array,
    frames: embeddings.shape[0],
    topClass: (await topIndex.data())[0],
    topScore: (await meanScores.max().data())[0],
  };
  tf.dispose([input, ...outputs, meanEmbedding, meanScores, topIndex]);
  return result;
}

export function l2Norm(v: Float32Array): number {
  let sum = 0;
  for (const x of v) sum += x * x;
  return Math.sqrt(sum);
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot / (l2Norm(a) * l2Norm(b));
}
