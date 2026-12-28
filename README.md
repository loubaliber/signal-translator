# Rocky Translator

Teach your browser a new sound from a few examples, and it recognizes that
sound live. Claps, whistles, a doorbell, a spoken word or a chord all work.
Everything runs on your device, and no audio is uploaded.

The name is a fan nod to Rocky, the alien in Andy Weir's *Project Hail Mary*
who speaks in musical chords. This project is not affiliated with the book,
its author or the film, and uses no material from them.

<!-- TODO: 20-second GIF: teach "clap" and "whistle", then recognize them. -->

**Live demo:** coming soon (Vercel). The demo works on a bundled sample clip,
so you don't need to allow the microphone to try it.

## Results

> Given 3 examples each of 5 sounds, the right matcher picks the right one
> **93%** of the time for everyday sounds and **99%** for chords, against 20%
> by chance. For spoken words, the best here manages only 39%.

The question this project answers: on short sounds, how well do hand-built
audio features compare with a pretrained sound model, and where does each win?

| Task (5 sounds per round) | Examples per sound | Hand-built features (MFCC) | Pitch features (chroma) | Pretrained model (YAMNet) |
|---|---|---|---|---|
| Chords (generated, new instrument at test time) | 1 / 3 / 5 | 23.3 / 27.3 / 28.4% | **97.5 / 99.4 / 99.8%** | 21.7 / 23.5 / 22.2% |
| Everyday sounds (ESC-50) | 1 / 3 / 5 | 50.4 / 59.1 / 63.1% | 25.9 / 28.7 / 30.3% | **88.1 / 92.7 / 93.0%** |
| Spoken words (Speech Commands, 10 words, new speaker at test time) | 1 / 3 / 5 | **36.1 / 39.0 / 41.3%** | 21.9 / 22.1 / 22.1% | 23.8 / 25.2 / 25.2% |

How to read it:

- Each number is the mean accuracy over 600 random rounds, with a 95%
  confidence interval. A round picks 5 sounds, gives the model 1, 3 or 5
  examples of each, and asks it to label 5 new clips of each.
- Examples and test clips never come from the same recording (ESC-50) or the
  same speaker (Speech Commands). Otherwise the scores would be too high.
- YAMNet was trained on AudioSet, which already covers most ESC-50 sound
  types, so its ESC-50 scores are not truly "new sounds."
- Scores on clean dataset clips are higher than you'll get from a laptop
  microphone in a noisy room.
- The chord clips are synthesized from pure harmonics, which suits chroma.
  Real instruments, with inharmonic overtones and reverb, will be harder.
  Full tables with confidence intervals are in `eval/results/`.
- No method here handles words well. YAMNet hears that a clip is speech, not
  which word; averaged over the clip, "yes" and "no" look alike to it. MFCC
  does better but still confuses speakers with words. Recognizing words from
  a few examples needs a speech model, which is out of scope here.

### Can it say "none of these"?

A useful matcher should notice when a sound is none of the ones it was taught.
Each round below adds 5 more sounds that have no examples. For every test
clip we take its similarity to the closest example, and measure how well that
one number tells taught sounds from untaught ones (AUROC: 0.50 is a coin flip,
1.00 is perfect).

| Task | Examples per sound | MFCC | Chroma | YAMNet |
|---|---|---|---|---|
| Chords | 1 / 3 / 5 | 0.52 / 0.53 / 0.52 | **0.97 / 0.99 / 0.99** | 0.50 / 0.51 / 0.50 |
| Everyday sounds (ESC-50) | 1 / 3 / 5 | 0.61 / 0.62 / 0.64 | 0.50 / 0.51 / 0.52 | **0.89 / 0.92 / 0.93** |
| Spoken words (Speech Commands) | 1 / 3 / 5 | **0.55 / 0.54 / 0.55** | 0.51 / 0.50 / 0.50 | 0.51 / 0.51 / 0.50 |


## How it works

1. **Capture.** The browser records from the microphone with echo
   cancellation, noise suppression and auto gain turned off. Those filters are
   tuned for speech and remove other sounds.
2. **Features.** Each clip becomes a list of numbers (a "fingerprint"):
   - MFCC: a hand-built summary of the sound's tone color.
   - Chroma: how much of each of the 12 musical notes is present.
   - YAMNet: a 1024-number embedding from Google's pretrained sound model,
     running in TensorFlow.js.
3. **Matching.** A new sound gets the label of the closest taught example. If
   nothing is close enough, the app says it doesn't know.

The app and the evaluation share the same feature code (`web/src/`), so the
numbers above come from exactly what runs in your browser.

## Run it locally

Needs Node.js 24 or later.

```bash
npm install
npm run dev -w web       # app at http://localhost:5173
npm test -w eval         # evaluation unit tests
```

### Reproduce the evaluation

```bash
npm run make:chords -w eval                       # 576 generated chord clips (seconds)
npm run download:esc50 -w eval                    # about 600 MB, into eval/data/ (not committed)
npm run download:speech -w eval                   # 2.4 GB download (resumes), keeps the 10 words (about 1 GB)
npm run episodes -w eval -- --dataset chords      # sample the rounds, into eval/out/
npm run features -w eval -- --dataset chords      # MFCC, chroma and YAMNet for every clip
npm run score -w eval -- --dataset chords         # results table, into eval/results/
npm run calibrate -w eval                         # app constants, into web/src/calibration.json
# Same three steps with --dataset esc50 or --dataset speech.
```

## Repository layout

| Path | What it is |
|---|---|
| `web/` | The browser app (Vite + TypeScript). Vercel serves this folder. |
| `web/src/features.ts` | Silence trim plus MFCC, chroma and YAMNet features, shared with `eval/`. |
| `web/src/matcher.ts` | Nearest-example matching with a "none of these" cutoff. |
| `web/public/models/yamnet/` | Self-hosted YAMNet weights (Apache 2.0). |
| `eval/` | Few-shot evaluation in Node: episode sampling, scoring, confidence intervals. |
| `translator.py`, `record.py` | The original Python desktop app. Being replaced by `web/`. |

## Data and licenses

| Data | License | In this repo? |
|---|---|---|
| YAMNet weights | Apache 2.0 | Yes, `web/public/models/yamnet/` |
| ESC-50 | CC BY-NC 3.0 (non-commercial) | No, downloaded by script |
| Speech Commands | CC BY 4.0 | No, downloaded by script |
| Generated chords and tones | Made by this repo's scripts | Yes |

## Status

- [x] YAMNet runs in the browser and matches Node exactly (cosine 1.00000).
- [x] Episode sampler with no shared recordings or speakers between examples and tests.
- [x] ESC-50 results: MFCC vs chroma vs YAMNet.
- [x] Generated chord set and chroma features.
- [x] Speech Commands results.
- [x] "None of these" (open-set) measurement.
- [x] Web app: teach, recognize, confidence, demo chords and sample, JSON export.
- [ ] Split a recording that holds several sounds.
- [ ] Live demo on Vercel and demo GIF.

## Legacy desktop app

The first version is a Python and Tkinter app (`translator.py`): one averaged
MFCC vector per label, matched by distance. It still runs:

```bash
pip install pyaudio numpy librosa matplotlib
python translator.py
```

It will be removed once the web app replaces it; git history keeps it.
