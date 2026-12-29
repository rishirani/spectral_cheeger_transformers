# Search at test time

**Question.** One pass of SCT turns a cut into another cut, without randomness, so a search has to create its own branches by perturbing cuts. Which cuts should be kept, how many should go through the network at once, and which ones deserve the slow refinement?

| Search | What it keeps |
|---|---|
| chains | every chain, however bad, plus perturbations of the best cuts found |
| beam | the best quarter of the batch after each round; the rest are perturbations of these |
| diverse beam | the same, but kept cuts differ in at least 5% of the nodes, and 1/8 of the batch are random starts |

The number after the name is how many cuts go through the network at once. "Refined fed back" lets refined cuts enter the beam.

**Refinement.** "Refine all" refines every distinct cut. All other searches refine a cut at once if it beats all earlier ones, and in addition the 8 best cuts not yet refined after every 64 proposed.

**Setup.** 25 validation graphs with 1,000 nodes (5 per family), 10 seconds per search and graph, one CPU core each, three graphs at a time. The models are the masked form and the form whose modes are fed back, both with 16 channels.

**Run.** `sh experiments/search/run.sh`

**Findings.** Mean excess in percent over the best cut known from any file in `results/search/` and `results/attention_forms/`. The paper also counts the cuts found later in `results/control/`, so its values are somewhat higher. The training seeds 1 and 2 of the attention forms came after this table. They improve the best known cut of four graphs by 0.1 to 0.6%, which would raise every mean by about 0.06. The last column is the number of graphs, out of 25, on which the search ends better / equal / worse than "chains 17" with the same model.

| Masked model | 1 s | 10 s | Against chains 17 |
|---|---|---|---|
| chains 17, refine all | 2.71 | 1.79 | 7 / 18 / 0 |
| chains 17 | 2.80 | 1.99 | |
| chains 64 | 1.98 | 1.31 | 10 / 11 / 4 |
| chains 128 | 2.03 | 1.15 | 10 / 12 / 3 |
| beam 17 | 4.02 | 3.13 | 4 / 12 / 9 |
| beam 64 | 2.00 | 1.71 | 4 / 15 / 6 |
| beam 128 | 1.92 | 1.39 | 10 / 13 / 2 |
| diverse beam 17 | 1.50 | 0.77 | 8 / 12 / 5 |
| **diverse beam 64** | 1.75 | **0.53** | 11 / 12 / 2 |
| diverse beam 128 | 1.86 | 0.54 | 12 / 12 / 1 |
| diverse beam 64, refined fed back | 1.15 | 0.57 | 12 / 13 / 0 |

| 10 s, by search seed | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| masked, chains 17 | 1.99 | 1.70 | 2.10 |
| masked, diverse beam 64 | 0.53 | 0.60 | 0.54 |
| modes fed back, chains 17 | 1.71 | 1.50 | 1.15 |

- Diversity is what helps. A plain beam is no better than chains of the same width, and the diverse beam is better than both at every width.
- With chains, the masked model gets stuck on two or three of the same three geometric graphs with every search seed. With the diverse beam it finds the best known cut, or one within 0.3% of it, on all geometric graphs and seeds.
- The masked model with the diverse beam is better than modes fed back with chains for all three search seeds.
- Selective refinement alone does not help: with chains 17 it is worse than refining everything on 7 graphs and better on none.
- Widths 64 and 128 are level. We use 64.
- The radius of the perturbations matters little between 5% and 40% of the nodes, and so does the choice between connected and scattered flips. The differences are no larger than those between search seeds (`radius.json`, 640 passes, three seeds).
- At a fixed number of passes, SCT is ahead of single-node moves after 1,600 cuts and level after 6,400 (`passes.json`, one seed). This does not make up for the time a pass takes.

**Limits.** One training seed per form. The search was chosen on these graphs, so its lead here is optimistic. Whether the network, and not the search, finds these cuts is the subject of [control](../control/).
