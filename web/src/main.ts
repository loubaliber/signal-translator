import * as tf from '@tensorflow/tfjs';
import type { GraphModel } from '@tensorflow/tfjs';
import { decodeToMono16k } from './audio.ts';
import calibrationJson from './calibration.json';
import { CHROMA_DIM } from './chroma.ts';
import { demoClips } from './demo.ts';
import { type Features, METHODS, type Method, extractFeatures } from './features.ts';
import { type Calibration, type Example, type Match, classify } from './matcher.ts';
import { MFCC_COEFFS } from './mfcc.ts';
import { record, type Recording } from './mic.ts';
import { fromFile, loadExamples, saveExamples, toFile } from './store.ts';
import { YAMNET_EMBEDDING_DIM, loadYamnet } from './yamnet.ts';

const MODEL_URL = '/models/yamnet/model.json';
const SAMPLE_URL = '/samples/a-minor-pluck.wav';
const MAX_SECONDS = 4;
const DIMS: Record<Method, number> = { yamnet: YAMNET_EMBEDDING_DIM, chroma: CHROMA_DIM, mfcc: 2 * MFCC_COEFFS };
const calibration = calibrationJson as Calibration;

const $ = <T extends HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const statusEl = $<HTMLParagraphElement>('#status');
const labelInput = $<HTMLInputElement>('#label');
const thresholdInput = $<HTMLInputElement>('#threshold');
const thresholdValue = $<HTMLOutputElement>('#threshold-value');
const thresholdNote = $<HTMLParagraphElement>('#threshold-note');
const labelsList = $<HTMLUListElement>('#labels');
const labelsEmpty = $<HTMLParagraphElement>('#labels-empty');
const resultBox = $<HTMLDivElement>('#result');
const resultLabel = $<HTMLParagraphElement>('#result-label');
const resultDetail = $<HTMLParagraphElement>('#result-detail');
const rankingList = $<HTMLOListElement>('#ranking');
const teachRecord = $<HTMLButtonElement>('#teach-record');
const recognizeRecord = $<HTMLButtonElement>('#recognize-record');
const clearButton = $<HTMLButtonElement>('#clear');

let examples: Example[] = loadExamples(DIMS);
let method: Method = 'yamnet';
const thresholds = Object.fromEntries(METHODS.map((m) => [m, calibration.thresholds[m].threshold])) as Record<Method, number>;
let lastQuery: Features | undefined;

// ---------- model ----------

let modelPromise: Promise<GraphModel> | undefined;
/** Loads YAMNet on first use, so the page opens instantly. */
function getModel(): Promise<GraphModel> {
  modelPromise ??= (async () => {
    setStatus('Loading the sound model (about 16 MB, once)…');
    await tf.ready();
    return loadYamnet(MODEL_URL);
  })();
  return modelPromise;
}

async function featuresOf(samples16k: Float32Array): Promise<Features> {
  const model = await getModel();
  setStatus('Analyzing…');
  return (await extractFeatures(model, samples16k)).features;
}

// ---------- UI helpers ----------

function setStatus(text: string) {
  statusEl.textContent = text;
}

/** Runs an action with every button disabled, and reports errors in the status line. */
async function busy(action: () => Promise<void>) {
  const buttons = [...document.querySelectorAll('button')].filter((b) => !b.classList.contains('recording'));
  buttons.forEach((b) => (b.disabled = true));
  try {
    await action();
  } catch (err) {
    setStatus(`Something went wrong: ${err instanceof Error ? err.message : String(err)}`);
    console.error(err);
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}

function addExample(label: string, features: Features) {
  examples.push({
    id: crypto.randomUUID(),
    label,
    features: Object.fromEntries(METHODS.map((m) => [m, Array.from(features[m], (x) => Number(x.toPrecision(6)))])) as Example['features'],
    addedAt: new Date().toISOString(),
  });
  saveExamples(examples);
  renderLabels();
}

function renderLabels() {
  const counts = new Map<string, number>();
  for (const ex of examples) counts.set(ex.label, (counts.get(ex.label) ?? 0) + 1);
  labelsList.replaceChildren(
    ...[...counts].sort(([a], [b]) => a.localeCompare(b)).map(([label, n]) => {
      const li = document.createElement('li');
      const name = document.createElement('span');
      name.className = 'name';
      name.textContent = label;
      const count = document.createElement('span');
      count.className = 'muted';
      count.textContent = `${n} example${n === 1 ? '' : 's'}`;
      const remove = document.createElement('button');
      remove.className = 'link';
      remove.textContent = 'remove';
      remove.addEventListener('click', () => {
        examples = examples.filter((ex) => ex.label !== label);
        saveExamples(examples);
        renderLabels();
        setStatus(`Removed "${label}".`);
      });
      li.append(name, count, remove);
      return li;
    }),
  );
  labelsEmpty.hidden = counts.size > 0;
}

function renderThreshold() {
  const cal = calibration.thresholds[method];
  thresholdInput.value = String(thresholds[method]);
  thresholdValue.textContent = thresholds[method].toFixed(3);
  const pct = (x: number) => `${Math.round(100 * x)}%`;
  thresholdNote.textContent =
    `Default ${cal.threshold.toFixed(3)}: in testing on ${cal.dataset === 'esc50' ? 'ESC-50 everyday sounds' : 'generated chords'}, ` +
    `it kept ${pct(cal.knownAccepted)} of taught sounds and turned away ${pct(cal.unknownRejected)} of untaught ones.`;
}

function showMatch(match: Match) {
  resultBox.hidden = false;
  if (match.ranking.length === 0) {
    resultLabel.textContent = 'Nothing taught yet';
    resultLabel.className = 'result-label none';
    resultDetail.textContent = 'Teach a few sounds first, or load the demo chords.';
    rankingList.replaceChildren();
    return;
  }
  const top = match.ranking[0];
  resultLabel.textContent = match.label ?? 'None of these';
  resultLabel.className = match.label ? 'result-label' : 'result-label none';
  resultDetail.textContent = match.label
    ? `Similarity ${top.similarity.toFixed(3)}, ${match.margin.toFixed(3)} ahead of the next sound.`
    : `Closest was "${top.label}" at ${top.similarity.toFixed(3)}, below the cutoff of ${thresholds[method].toFixed(3)}.`;
  rankingList.replaceChildren(
    ...match.ranking.slice(0, 5).map(({ label, similarity }) => {
      const li = document.createElement('li');
      const bar = document.createElement('span');
      bar.className = 'bar';
      bar.style.width = `${Math.max(2, Math.round(120 * Math.max(0, similarity)))}px`;
      li.append(`${label} (${similarity.toFixed(3)})`, bar);
      return li;
    }),
  );
}

function recognize(query: Features): Match {
  lastQuery = query;
  const match = classify(examples, query, method, thresholds[method], calibration);
  showMatch(match);
  setStatus('');
  return match;
}

// ---------- recording ----------

let active: { button: HTMLButtonElement; recording: Recording } | undefined;

/** First click starts recording, second click (or the time limit) stops it. */
async function toggleRecording(button: HTMLButtonElement, idleText: string, onAudio: (samples: Float32Array) => Promise<void>) {
  if (active) {
    if (active.button === button) await active.recording.stop();
    return;
  }
  let recording: Recording;
  try {
    recording = await record(MAX_SECONDS);
  } catch (err) {
    setStatus(`Microphone unavailable: ${err instanceof Error ? err.message : String(err)}`);
    return;
  }
  active = { button, recording };
  button.classList.add('recording');
  button.textContent = 'Stop';
  setStatus(`Recording (up to ${MAX_SECONDS} s)… make the sound, then click Stop.`);
  const samples = await recording.done;
  active = undefined;
  button.classList.remove('recording');
  button.textContent = idleText;
  await busy(() => onAudio(samples));
}

function currentLabel(): string | undefined {
  const label = labelInput.value.trim();
  if (!label) {
    setStatus('Type a name for the sound first.');
    labelInput.focus();
    return undefined;
  }
  return label;
}

// ---------- events ----------

document.querySelectorAll<HTMLInputElement>('input[name="method"]').forEach((input) =>
  input.addEventListener('change', () => {
    method = input.value as Method;
    renderThreshold();
    if (lastQuery) recognize(lastQuery);
  }),
);

thresholdInput.addEventListener('input', () => {
  thresholds[method] = Number(thresholdInput.value);
  thresholdValue.textContent = thresholds[method].toFixed(3);
  if (lastQuery) recognize(lastQuery);
});
$<HTMLButtonElement>('#threshold-reset').addEventListener('click', () => {
  thresholds[method] = calibration.thresholds[method].threshold;
  renderThreshold();
  if (lastQuery) recognize(lastQuery);
});

teachRecord.addEventListener('click', () => {
  const label = active ? '' : currentLabel();
  if (label === undefined) return;
  void toggleRecording(teachRecord, 'Record example', async (samples) => {
    addExample(label, await featuresOf(samples));
    setStatus(`Added an example of "${label}".`);
  });
});

$<HTMLInputElement>('#teach-file').addEventListener('change', (event) => {
  const input = event.target as HTMLInputElement;
  const label = currentLabel();
  const files = [...(input.files ?? [])];
  input.value = '';
  if (!label || files.length === 0) return;
  void busy(async () => {
    for (const file of files) addExample(label, await featuresOf(await decodeToMono16k(await file.arrayBuffer())));
    setStatus(`Added ${files.length} example${files.length === 1 ? '' : 's'} of "${label}".`);
  });
});

recognizeRecord.addEventListener('click', () => {
  void toggleRecording(recognizeRecord, 'Listen', async (samples) => {
    recognize(await featuresOf(samples));
  });
});

$<HTMLInputElement>('#recognize-file').addEventListener('change', (event) => {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (file) void busy(async () => void recognize(await featuresOf(await decodeToMono16k(await file.arrayBuffer()))));
});

async function recognizeSample(): Promise<Match> {
  const response = await fetch(SAMPLE_URL);
  return recognize(await featuresOf(await decodeToMono16k(await response.arrayBuffer())));
}
$<HTMLButtonElement>('#recognize-sample').addEventListener('click', () => void busy(async () => void (await recognizeSample())));

async function loadDemo() {
  const clips = demoClips();
  for (const [i, clip] of clips.entries()) {
    setStatus(`Teaching demo chords ${i + 1}/${clips.length}…`);
    addExample(clip.label, await featuresOf(clip.samples));
  }
  // Chords are about pitch, so switch to the matcher that hears it.
  $<HTMLInputElement>('input[name="method"][value="chroma"]').checked = true;
  method = 'chroma';
  renderThreshold();
  setStatus('Loaded 4 demo chords, 3 examples each, and switched to "Notes and chords". Try the sample chord.');
}
$<HTMLButtonElement>('#demo').addEventListener('click', () => void busy(loadDemo));

$<HTMLButtonElement>('#export').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(toFile(examples))], { type: 'application/json' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = `rocky-translator-${new Date().toISOString().slice(0, 10)}.json`;
  link.click();
  URL.revokeObjectURL(link.href);
  setStatus(`Exported ${examples.length} examples.`);
});

$<HTMLInputElement>('#import').addEventListener('change', (event) => {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;
  void busy(async () => {
    const imported = fromFile(JSON.parse(await file.text()), DIMS);
    const known = new Set(examples.map((ex) => ex.id));
    const fresh = imported.filter((ex) => !known.has(ex.id));
    examples.push(...fresh);
    saveExamples(examples);
    renderLabels();
    setStatus(`Imported ${fresh.length} examples${fresh.length < imported.length ? ` (${imported.length - fresh.length} already here)` : ''}.`);
  });
});

// Two clicks to delete everything, without a blocking confirm dialog.
let clearArmed: ReturnType<typeof setTimeout> | undefined;
clearButton.addEventListener('click', () => {
  if (!clearArmed) {
    clearButton.textContent = 'Click again to delete all';
    clearArmed = setTimeout(() => {
      clearArmed = undefined;
      clearButton.textContent = 'Delete all';
    }, 4000);
    return;
  }
  clearTimeout(clearArmed);
  clearArmed = undefined;
  clearButton.textContent = 'Delete all';
  examples = [];
  saveExamples(examples);
  renderLabels();
  setStatus('Deleted all examples.');
});

renderLabels();
renderThreshold();

// ?run=demo loads the demo chords and recognizes the sample, for headless checks.
if (new URLSearchParams(location.search).get('run') === 'demo') {
  void busy(async () => {
    examples = [];
    await loadDemo();
    const match = await recognizeSample();
    (window as unknown as { rockyResult: unknown }).rockyResult = { method, backend: tf.getBackend(), ...match };
  });
}
