# Speech Commands (10 words, test split): few-shot results

5-way episodes, 5 queries per label, 600 episodes per setting, seed 1.
Nearest neighbor by cosine similarity (k = 1). Support and query never share a speaker anywhere in an episode.
Mean accuracy with 95% confidence interval. Chance is 20%.

| Method | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| MFCC (26-d, z-scored) | 36.1% ± 0.9 | 39.0% ± 0.9 | 41.3% ± 0.9 |
| Chroma (12-d) | 21.9% ± 0.6 | 22.1% ± 0.6 | 22.1% ± 0.7 |
| YAMNet (1024-d) | 23.8% ± 0.6 | 25.2% ± 0.7 | 25.2% ± 0.7 |

## Open set: can it say "none of these"?

Each episode adds 5 labels with no support clips and 5 queries each. For every
query we take the similarity to its nearest support clip, and measure how well
that separates known queries from unknown ones (AUROC; 0.50 is chance, 1.00
is perfect). Mean with 95% confidence interval.

| Method | 1-shot | 3-shot | 5-shot |
|---|---|---|---|
| MFCC (26-d, z-scored) | 0.55 ± 0.01 | 0.54 ± 0.01 | 0.55 ± 0.01 |
| Chroma (12-d) | 0.51 ± 0.01 | 0.50 ± 0.01 | 0.50 ± 0.01 |
| YAMNet (1024-d) | 0.51 ± 0.01 | 0.51 ± 0.01 | 0.50 ± 0.01 |

Ten command words (yes, no, up, down, left, right, on, off, stop, go) from the
official test split, about 250 speakers. Support and query come from different
people, so a method must recognize the word, not the voice.
