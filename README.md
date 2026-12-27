# Rocky Translator

A desktop app that listens to short spoken/vocal signals through your microphone, fingerprints them using audio features (FFT + MFCC), and matches them against a library of previously learned signals — letting you teach it custom "words" and have it recognize them again later.

## What's in this repo

| File | Purpose |
|---|---|
| `translator.py` | The main application. Passive listening, live spectrum plot, recording, feature extraction, similarity matching, and a labeling UI for teaching new signals. |
| `record.py` | A minimal standalone voice recorder (Tkinter + PyAudio). Records to `recording1.wav`, `recording2.wav`, etc. Useful as a simple audio-capture utility independent of the translator/classifier. |
| `signal_templates.json` | The signal database. Stores one 13-dimensional MFCC feature vector per learned label. Ships with three example signals: `Hello`, `Hi`, and `Thank you`. |

## How it works

### 1. Capture
Audio is streamed from the microphone in fixed-size chunks (2048 samples at 44.1kHz) via PyAudio.

### 2. Frequency analysis (`FFTProcessor`)
Each chunk is windowed (Hann window) and passed through a real FFT to produce a magnitude spectrum. Magnitudes below a noise threshold are zeroed out so background hiss isn't treated as signal. This spectrum drives the live plot and the "Dominant Frequency" readout.

### 3. Feature extraction (`FeatureExtractor`)
For each non-silent chunk, 13 MFCC (Mel-Frequency Cepstral Coefficient) values are computed with `librosa`. MFCCs capture the timbral/spectral shape of a sound in a way that's more robust for matching than raw frequency content — this is the "fingerprint" of the signal.

### 4. Matching (`SimilarityStrategy`)
Two interchangeable strategies compare a feature vector against the stored templates:
- **EuclideanSimilarity** (default) — normalizes both vectors, then converts distance into a 0–1 similarity score.
- **CosineSimilarity** — cosine of the angle between the two vectors.

A match is only reported if the best score clears a configurable threshold (default `0.85`).

### 5. Modes of operation (`VoiceRecorder`)
- **Passive listening** — continuously analyzes incoming audio and reports the closest match (or "silence" / "N/A") in real time, without saving anything.
- **Active recording** — triggered by the Record button. Captures audio to a `.wav` file, averages the MFCC vectors collected during the session into one aggregate vector, and classifies it once recording stops.

### 6. Labeling and learning (`SignalDatabase`, `SignalClassifier`, `GUI`)
After a recording is classified, a popup lets you type a label and choose whether to save it:
- **Label matches an existing entry** → the template is blended with the new sample (`update_template`, default learning rate `0.1`) so it adapts gradually instead of being overwritten outright.
- **Label is new + "Save as new signal" is checked** → a brand-new template is created.
- **Label is new but the checkbox is unchecked** → treated as a lookup only; nothing is saved.

The database is persisted to `signal_templates.json` after every change, and includes a `feature_dim` tag so incompatible legacy templates (built with a different MFCC dimension) are safely dropped on load instead of crashing the app.

## Requirements

- Python 3.14 (pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/)
- [PyAudio](https://pypi.org/project/PyAudio/)
- [NumPy](https://pypi.org/project/numpy/)
- [librosa](https://pypi.org/project/librosa/)
- [Matplotlib](https://pypi.org/project/matplotlib/)
- Tkinter (usually bundled with Python; on Linux you may need `python3-tk`)
- A working microphone

Install the Python dependencies (uv creates `.venv` from `pyproject.toml` and `uv.lock`):

```bash
uv sync
```

> **Note:** PyAudio depends on PortAudio. If `uv sync` fails to build PyAudio, install the system library first (e.g. `sudo apt install portaudio19-dev` on Debian/Ubuntu, or `brew install portaudio` on macOS).

## Usage

### Run the translator
```bash
uv run translator.py
```
The app opens listening automatically. The live spectrum plot, dominant frequency, detected signal, confidence score, and count of learned signals are all shown in the window.

- Click **Record** to start capturing a signal; click it again (now red) to stop.
- Once stopped, a popup shows the best match and lets you confirm/correct the label.
- Check **"Save as new signal if not found"** to teach the app a brand-new signal; leave it unchecked to just look up a match without saving.

### Run the standalone recorder
```bash
uv run record.py
```
A simple Record/Stop button that saves each session as `recordingN.wav` in the current directory. No classification — just capture.

## Signal database format

`signal_templates.json`:

```json
{
    "feature_dim": 13,
    "templates": {
        "Hello": [ /* 13 MFCC coefficients */ ],
        "Hi": [ /* 13 MFCC coefficients */ ],
        "Thank you": [ /* 13 MFCC coefficients */ ]
    }
}
```

- `feature_dim` — the MFCC vector length the database was built with. Used to detect and discard incompatible legacy entries.
- `templates` — a map of label → 13-value MFCC feature vector, one per learned signal.

You can seed your own vocabulary by deleting the entries and teaching new ones through the app, or by editing this file directly if you already have precomputed feature vectors.

## Notes & limitations

- Matching relies on a single averaged MFCC vector per recording, so it works best for short, consistent, single-word or single-phrase signals rather than long sentences.
- The similarity threshold and learning rate are set in code (`SignalClassifier.threshold`, `update_template`'s `learning_rate`) and aren't currently exposed in the UI.
- `record.py` and `translator.py` are independent entry points; `record.py` does not use the feature extraction/classification pipeline at all.
