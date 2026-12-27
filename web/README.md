# web

The Rocky Translator app: Vite + TypeScript, and everything runs on the
device. Teach a few examples of each sound (microphone or file), then it
names new sounds by their closest example, or says "none of these".

```bash
npm install            # run once at the repo root (npm workspaces)
npm run dev            # http://localhost:5173
npm run build          # type-check and build to dist/
npm run demo-sample    # regenerate public/samples/a-minor-pluck.wav
npm run fixture        # regenerate public/samples/a-minor-chord.wav (spike clip)
npm run embed:node     # same YAMNet code in Node (CPU backend)
```

`?run=demo` loads the demo chords and recognizes the sample on page load, for
headless checks (it replaces any stored examples).

## How it fits together

| File | What it does |
|---|---|
| `src/mic.ts` | Records up to 4 s with echo cancellation, noise suppression and auto gain off. |
| `src/features.ts` | Trims silence, then computes MFCC, chroma and YAMNet. The evaluation uses the same function. |
| `src/matcher.ts` | Nearest example by cosine similarity, ranking, margin, and the "none of these" cutoff. |
| `src/calibration.json` | MFCC z-score constants and default cutoffs, written by `npm run calibrate -w eval`. |
| `src/store.ts` | Examples in localStorage; JSON export and import. |
| `src/demo.ts` | Four demo chords, generated with the evaluation's synthesizer. |

Every example stores all three feature types, so switching "Match by" never
needs re-recording.

## Spike result (2026-12-27)

On the 1.5 s A minor chord, Safari (CPU and WebGL backends) and Node (CPU)
produce the same 1024-d mean embedding: cosine similarity 1.00000, 3 frames.
Getting there needed one fix: decode audio straight to 16 kHz. Decoding at
44.1 kHz and rendering down to 16 kHz resampled twice and dropped the cosine to
0.974.
