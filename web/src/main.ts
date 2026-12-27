import * as tf from '@tensorflow/tfjs';
import type { GraphModel } from '@tensorflow/tfjs';
import { decodeToMono16k } from './audio.ts';
import { YAMNET_SAMPLE_RATE, embed, l2Norm, loadYamnet } from './yamnet.ts';

const MODEL_URL = '/models/yamnet/model.json';
const SAMPLE_URL = '/samples/a-minor-chord.wav';

const statusEl = document.querySelector<HTMLParagraphElement>('#status')!;
const outputEl = document.querySelector<HTMLPreElement>('#output')!;
const sampleButton = document.querySelector<HTMLButtonElement>('#run-sample')!;
const fileInput = document.querySelector<HTMLInputElement>('#file')!;

let modelPromise: Promise<{ model: GraphModel; loadMs: number }> | undefined;

// Load lazily on first use, so the page itself opens instantly.
function getModel() {
  modelPromise ??= (async () => {
    statusEl.textContent = 'Loading YAMNet (about 16 MB)…';
    // ?backend=cpu|webgl|wasm picks the TF.js backend (default: TF.js's choice).
    const backend = new URLSearchParams(location.search).get('backend');
    if (backend) await tf.setBackend(backend);
    await tf.ready();
    const t0 = performance.now();
    const model = await loadYamnet(MODEL_URL);
    return { model, loadMs: performance.now() - t0 };
  })();
  return modelPromise;
}

async function run(label: string, data: ArrayBuffer) {
  sampleButton.disabled = true;
  try {
    const { model, loadMs } = await getModel();
    statusEl.textContent = `Embedding ${label}…`;
    const waveform = await decodeToMono16k(data);
    const t0 = performance.now();
    const result = await embed(model, waveform);
    const inferMs = performance.now() - t0;

    const summary = {
      runtime: `browser, tfjs ${tf.version.tfjs}, backend ${tf.getBackend()}`,
      file: label,
      seconds: waveform.length / YAMNET_SAMPLE_RATE,
      loadMs: Math.round(loadMs),
      inferMs: Math.round(inferMs),
      frames: result.frames,
      dim: result.embedding.length,
      norm: Number(l2Norm(result.embedding).toFixed(4)),
      topClass: result.topClass,
      topScore: Number(result.topScore.toFixed(4)),
      first8: Array.from(result.embedding.slice(0, 8), (x) => Number(x.toFixed(4))),
    };
    outputEl.textContent = JSON.stringify(summary, null, 2);
    // Exposed so the Node output can be compared with the browser output.
    (window as unknown as { yamnetResult: unknown }).yamnetResult = {
      ...summary,
      embedding: Array.from(result.embedding),
      waveform: Array.from(waveform),
    };
    statusEl.textContent = 'Done.';
  } catch (err) {
    statusEl.textContent = `Failed: ${err instanceof Error ? err.message : String(err)}`;
    throw err;
  } finally {
    sampleButton.disabled = false;
  }
}

async function runSample() {
  const response = await fetch(SAMPLE_URL);
  await run('a-minor-chord.wav', await response.arrayBuffer());
}

sampleButton.addEventListener('click', runSample);

// ?run=sample embeds the sample on load, for headless checks.
if (new URLSearchParams(location.search).get('run') === 'sample') void runSample();

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  if (file) await run(file.name, await file.arrayBuffer());
});
