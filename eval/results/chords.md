# Generated chords: few-shot results

5-way episodes, 5 queries per label, 600 episodes per setting, seed 1.
Nearest neighbor by cosine similarity (k = 1). Support and query never share a timbre anywhere in an episode.
Mean accuracy with 95% confidence interval. Chance is 20%.

| Method | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| MFCC (26-d, z-scored) | 23.3% ± 0.7 | 27.3% ± 0.8 | 28.4% ± 0.8 |
| Chroma (12-d) | 97.5% ± 0.3 | 99.4% ± 0.1 | 99.8% ± 0.1 |
| YAMNet (1024-d) | 21.7% ± 0.6 | 23.5% ± 0.6 | 22.2% ± 0.6 |

24 labels: 12 roots x major/minor, 6 timbres (sine, saw, square, organ, pluck,
e-piano). Each episode teaches with some timbres and tests on the others, so a
method must recognize the chord, not the instrument. Octave, inversion, detune,
length and noise vary per clip.
