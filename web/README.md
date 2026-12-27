# web

Browser app for Rocky Translator: Vite + TypeScript, everything runs on the
device. Right now it is the YAMNet spike: load YAMNet in TensorFlow.js from
self-hosted weights and embed one clip.

```bash
npm install          # run once at the repo root (npm workspaces)
npm run dev          # http://localhost:5173, click "Embed sample chord"
npm run build        # type-check and build to dist/
npm run fixture      # regenerate public/samples/a-minor-chord.wav
npm run embed:node   # same YAMNet code in Node (CPU backend)
```

URL options: `?run=sample` embeds the sample on load, and `?backend=cpu|webgl`
picks the TF.js backend.

`src/yamnet.ts` and `src/wav.ts` are shared by the app and the Node scripts, so
evaluation numbers come from the same feature code the app runs.

## Spike result (2026-12-27)

On the 1.5 s A minor chord, Safari (CPU and WebGL backends) and Node (CPU)
produce the same 1024-d mean embedding: cosine similarity 1.00000, 3 frames.
Getting there needed one fix: decode audio straight to 16 kHz. Decoding at
44.1 kHz and rendering down to 16 kHz resampled twice and dropped the cosine to
0.974.
