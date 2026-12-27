# ESC-50: few-shot results

5-way episodes, 5 queries per label, 600 episodes per setting, seed 1.
Nearest neighbor by cosine similarity (k = 1). Support and query never share a source recording.
Mean accuracy with 95% confidence interval. Chance is 20%.

| Method | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| MFCC (26-d, z-scored) | 50.4% ± 1.0 | 59.1% ± 1.0 | 63.1% ± 0.9 |
| Chroma (12-d) | 25.9% ± 0.7 | 28.7% ± 0.8 | 30.3% ± 0.8 |
| YAMNet (1024-d) | 88.1% ± 0.8 | 92.7% ± 0.6 | 93.0% ± 0.5 |

## Open set: can it say "none of these"?

Each episode adds 5 labels with no support clips and 5 queries each. For every
query we take the similarity to its nearest support clip, and measure how well
that separates known queries from unknown ones (AUROC; 0.50 is chance, 1.00
is perfect). Mean with 95% confidence interval.

| Method | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| MFCC (26-d, z-scored) | 0.61 ± 0.01 | 0.62 ± 0.01 | 0.64 ± 0.01 |
| Chroma (12-d) | 0.50 ± 0.01 | 0.51 ± 0.01 | 0.52 ± 0.01 |
| YAMNet (1024-d) | 0.89 ± 0.01 | 0.92 ± 0.00 | 0.93 ± 0.00 |

YAMNet was trained on AudioSet, which covers most ESC-50 sound types,
so its scores here are not truly "new sounds."
