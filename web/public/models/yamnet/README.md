# YAMNet (TF.js)

Google's YAMNet audio event model, converted to TensorFlow.js. It is
self-hosted here because the old tfhub.dev URLs no longer serve it.

- Source: https://www.kaggle.com/models/google/yamnet/tfJs/tfjs/1
- License: Apache 2.0
- Download SHA-256 (tar.gz): 604467f7ce0900a27a05f274c7e7a46effbb936788a7cee84648238de5c97c82
- Input: mono float32 waveform at 16 kHz, values in [-1, 1].
- Outputs: `Identity:0` class scores [frames, 521], `Identity_1:0` embeddings
  [frames, 1024], `Identity_2:0` log-mel spectrogram [frames, 64]. Frames are
  0.96 s with a 0.48 s hop.
