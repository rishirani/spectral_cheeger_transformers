# Attention between the cut and the modes

**Question.** SCT feeds its output cut back in, many times per graph. Should the modes attend to the cut? Should a pass start from the true modes, or from the modes that the last pass returned?

| Form | Modes attend to the cut | Each pass starts from | Work per pass |
|---|---|---|---|
| full attention | yes | the true modes | all K+1 tokens |
| masked | no | the true modes | the cut token only; the modes are cached |
| modes fed back | yes | the last pass's output modes | all K+1 tokens |

The masked form is much faster, but its modes cannot adapt to the cut. The experiment tests whether the additional search that it can do in the same time makes up for this.

**Setup.** The three models have 16 channels, 6,224 parameters, the same training steps and the same seed. Each one runs the beam search for 10 seconds per graph, on one CPU core and on a GPU. The graphs are 25 validation graphs with 1,000 nodes (5 per family), because this experiment chooses a design. METIS + MQI and spectral multistart are included for reference. When modes are fed back, a chain returns to the true modes every 10 passes, the number seen in training.

**Run.** `sh experiments/attention_forms/run.sh`

**Findings.** Mean excess over the best known cut, in percent, over the 25 graphs. The last column is the median number of search rounds in 10 seconds.

| Method | 0.3 s | 1 s | 3 s | 10 s | Rounds |
|---|---|---|---|---|---|
| Full attention, CPU | 8.92 | 3.01 | 2.25 | 1.69 | 31 |
| Masked, CPU | 3.41 | 2.41 | 1.89 | 1.60 | 366 |
| Modes fed back, CPU | 9.52 | 3.33 | 2.30 | 0.83 | 23 |
| Full attention, GPU | 3.37 | 2.29 | 1.86 | 1.57 | 83 |
| Masked, GPU | 3.25 | 2.26 | 1.85 | 1.57 | 550 |
| Modes fed back, GPU | 4.93 | 2.30 | 1.52 | 0.45 | 64 |
| METIS + MQI | 2.64 | 1.90 | 1.29 | 1.01 | |
| Spectral multistart | 2.39 | 1.45 | 1.12 | 0.92 | |

- The masked form is ahead early on the CPU. After 1 second it is better than modes fed back on 13 graphs and worse on 1.
- Modes fed back has the lowest mean after 10 seconds, but this rests on few graphs. Against the masked form it is better on 8 graphs, equal on 10 and worse on 7 on the CPU, and 8, 11 and 6 on the GPU.
- Most of the difference in the means comes from two geometric graphs, where the masked form ends 15% and 9% above the best known cut and modes fed back finds it. Full attention also misses the first of them.
- Masked is no worse than full attention on 22 of 25 graphs on the CPU after 10 seconds.

**Limits.** One training seed and one search seed per form, so the choice between masked and modes fed back is open. [search](../search/) repeats both with more search seeds.
