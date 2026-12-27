# Generated chords: few-shot results

5-way episodes, 5 queries per label, 600 episodes per setting, seed 1.
Nearest neighbor by cosine similarity (k = 1). Support and query never share a timbre anywhere in an episode.
Mean accuracy with 95% confidence interval. Chance is 20%.

| Method | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| MFCC (26-d, z-scored) | 23.3% ± 0.7 | 27.3% ± 0.8 | 28.4% ± 0.8 |
| Chroma (12-d) | 97.5% ± 0.3 | 99.4% ± 0.1 | 99.8% ± 0.1 |
| YAMNet (1024-d) | 21.7% ± 0.6 | 23.5% ± 0.6 | 22.2% ± 0.6 |

## Open set: can it say "none of these"?

Each episode adds 5 labels with no support clips and 5 queries each. For every
query we take the similarity to its nearest support clip, and measure how well
that separates known queries from unknown ones (AUROC; 0.50 is chance, 1.00
is perfect). Mean with 95% confidence interval.

| Method | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| MFCC (26-d, z-scored) | 0.52 ± 0.01 | 0.53 ± 0.01 | 0.52 ± 0.01 |
| Chroma (12-d) | 0.97 ± 0.00 | 0.99 ± 0.00 | 0.99 ± 0.00 |
| YAMNet (1024-d) | 0.50 ± 0.01 | 0.51 ± 0.01 | 0.50 ± 0.01 |

24 labels: 12 roots x major/minor, 6 timbres (sine, saw, square, organ, pluck,
e-piano). Each episode teaches with some timbres and tests on the others, so a
method must recognize the chord, not the instrument. Octave, inversion, detune,
length and noise vary per clip.
