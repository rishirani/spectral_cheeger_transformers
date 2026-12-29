# Attention between the cut and the modes

**Question.** SCT feeds its output cut back in, many times per graph. Should the modes attend to the cut? Should a pass start from the true modes, or from the modes that the last pass returned?

| Form | Modes attend to the cut | Each pass starts from | Work per pass |
|---|---|---|---|
| full attention | yes | the true modes | all K+1 tokens |
| masked | no | the true modes | the cut token only; the modes are cached |
| modes fed back | yes | the last pass's output modes | all K+1 tokens |

The masked form is much faster, but its modes cannot adapt to the cut. The experiment tests whether the additional search that it can do in the same time makes up for this.

**Setup.** The three models have 16 channels, 6,224 parameters, the same training steps and the same three training seeds. Each one runs the beam search for 10 seconds per graph, on one CPU core and on a GPU. The graphs are 25 validation graphs with 1,000 nodes (5 per family), because this experiment chooses a design. METIS + MQI and spectral multistart are included for reference. When modes are fed back, a chain returns to the true modes every 10 passes, the number seen in training.

**Run.** `sh experiments/attention_forms/run.sh`, then `sh experiments/ablations/run.sh` (more seeds of the masked form), then `sh experiments/attention_forms/seeds.sh`. The last script trains two more seeds of the other two forms and times all three seeds in one session on an otherwise idle machine. METIS and multistart made the same number of cuts in the three timed runs, to within 1%.

**Output.** `results/attention_forms/attention_forms.json` (training seed 0), `attention_forms_seed1.json`, `attention_forms_seed2.json`, and `speed.json`. The plot shows seed 0.

**Findings.** Mean excess in percent over the best cut found in these three runs, over 25 graphs and three training seeds. In brackets: the three seeds. The last column is the median number of search rounds in 10 seconds.

| Method | 0.3 s | 1 s | 3 s | 10 s | Rounds |
|---|---|---|---|---|---|
| Full attention, CPU | 9.07 | 3.03 | 2.42 | 2.01 (1.84, 2.12, 2.08) | 32 |
| Masked, CPU | 2.43 | 1.98 | 1.75 | 1.53 (1.72, 1.38, 1.49) | 515 |
| Modes fed back, CPU | 9.68 | 3.21 | 2.36 | **1.00** (0.97, 1.12, 0.90) | 24 |
| Full attention, GPU | 3.28 | 2.47 | 2.08 | 1.80 (1.67, 1.87, 1.87) | 90 |
| Masked, GPU | 2.30 | 1.93 | 1.59 | 1.46 (1.68, 1.30, 1.40) | 947 |
| Modes fed back, GPU | 3.85 | 2.38 | 1.27 | **0.71** (0.58, 0.85, 0.71) | 69 |
| METIS + MQI | 2.41 | 1.83 | 1.34 | 1.09 | |
| Spectral multistart | 2.03 | 1.34 | 1.15 | 0.81 | |

One round of 64 cuts takes 61 ms masked, 1,230 ms with full attention and 1,693 ms with modes fed back on the CPU, and 20, 433 and 586 ms on the GPU (`speed.json`, seed 0).

- **Masked is better than full attention in the same time**, at every time in the table. After 10 seconds it is better / equal / worse on 34 / 35 / 6 pairs of a seed and a graph on the CPU, and on 31 / 36 / 8 on the GPU.
- **Masked is better than modes fed back early.** After 1 second the counts are 39 / 35 / 1 on the CPU and 31 / 38 / 6 on the GPU.
- **Modes fed back has the lowest mean after 10 seconds**, in every seed. The counts against it are nearly even: 23 / 35 / 17 on the CPU and 19 / 37 / 19 on the GPU. The difference in the means comes from geometric graphs, where the masked chains get stuck (mean 4.12, against 0.11 and 0.00).
- This experiment uses parallel chains without single-node moves. [search](../search/) shows that the diverse beam frees the masked form on geometric graphs. Modes fed back cannot use a beam that prunes. The final SCT is the masked form with the diverse beam and moves.
- **Without search**, on 100 graphs with 100 nodes, 10 passes from the spectral cut give 1.18 (full), 1.46 (masked) and 1.00 (modes fed back), over three training seeds (`results/ablations/ablations.json`). The mask costs accuracy per pass, and pays for it with speed.

**Limits.** One search seed, and validation graphs, because this experiment chooses a design.
