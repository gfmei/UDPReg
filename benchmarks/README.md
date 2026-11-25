# Verified development results

[results.json](results.json) contains the portable metrics from the bounded
2026-11-25 study. Raw logs, snapshots, checkpoints and historical reports are
kept outside the source repository.

| Checkpoint | Updates | 3DMatch RR / FMR | 3DLoMatch RR / FMR |
| --- | ---: | ---: | ---: |
| Previous selected model | 8,492 | 35.30 / 37.71 | 3.30 / 1.97 |
| Continued existing recipe | 9,772 | 38.96 / 43.41 | 4.61 / 2.91 |
| Overlap-controlled augmentation | 9,772 | 39.79 / 41.02 | 5.05 / 3.13 |

These are percentages from all 1,623 / 1,781 benchmark pairs on the first
augmentation seed, with full 2 cm inputs and the same correspondence-based
RANSAC protocol. The sampler's advantage did not repeat on the second seed's
256-pair subsets: control RR was 41.35 / 6.19, versus 40.68 / 4.33 for the sampler.

The existing recipe remains selected. Two augmentation/subset seeds share
one unsupervised warmstart; these are not independent initialization seeds
or converged results. FPFH teacher and superpoint support were added after
this study and have no benchmark accuracy claim here.
