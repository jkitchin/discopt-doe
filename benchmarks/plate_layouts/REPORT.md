# Plate layouts: what other tools offer, and what a good layout is worth

## Features

From each project's public documentation, read in December 2026. **None of the other tools was
run**, so this says what they describe, not how well they do it. "-" means that the pages read
do not mention it, not that it is known to be absent.

| | discopt-doe | [PLAID](https://github.com/pharmbio/plaid) | [designit](https://bedapub.github.io/designit/) | [blocksdesign](https://cran.r-project.org/package=blocksdesign) | [platetools](https://github.com/Swarchal/platetools) | [plater](https://docs.ropensci.org/plater/) | [Synthace](https://www.synthace.com/how-we-enable-powerful-experiments) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kind | Python | MiniZinc model | R | R | R | R | commercial |
| Chooses the conditions too | yes | - | - | yes | - | - | yes |
| Layout method | swap search | constraint programming | swaps, annealing | D-optimal, algebraic | - | - | - |
| Rows, columns balanced | yes | yes | yes | yes (crossed blocks) | - | - | - |
| Factor settings balanced | yes | - | yes | treatment model | - | - | - |
| Replicates or controls kept apart | preference | guaranteed for controls | plate scores | - | - | - | - |
| Dose series kept on one plate | yes | yes | - | - | - | - | - |
| Copies on the same or different plates | yes | yes | - | - | - | - | - |
| Empty border of any width | yes | yes | - | - | - | - | - |
| Factors set per plate | yes | - | custom score | nested blocks | - | - | - |
| Custom scoring function | no | edit the model | yes | - | - | - | - |
| Position effects in the analysis | yes | - | - | - | B-score | - | - |
| Z', SSMD | yes | - | - | - | - | - | Z' |
| Dose-response fits | yes | - | - | - | - | - | yes |
| Plate-shaped files | read, write | - | - | - | - | read, view | - |
| Transfer volumes | yes | - | - | - | - | - | yes |
| Runs the liquid handler | no | - | - | - | - | - | yes |
| Graphical interface | no | web, desktop | - | - | - | - | yes |

Where the others go further: PLAID *guarantees* its spacing rules, where `plate_layout` treats
them as a preference; `designit` accepts any scoring function; Synthace drives the instruments
and PLAID and Synthace have a graphical interface.

JMP builds plate designs from community templates with plate, row and column as covariates; its
own documentation could not be read. The same goes for the COMPD paper (AAAI-26), a successor
of PLAID.

## Simulation

`uv run python benchmarks/plate_layouts/run.py` (about 40 s on 4 cores). All layouts use the same 96 wells,
noise SD 1, and are analysed by this package. *Difference from control*: 20 conditions in 4
wells each against 16 control wells; with no position effects at all the best possible error is
sqrt(1/4 + 1/16) = 0.559. *log10 EC50*: 5 compounds, 8 doses in duplicate, 8 wells of each control.
The bowl is a power of the distance to the centre, which none of the position models
reproduces exactly.

RMS error, 12 layouts x 8 noise draws:

| estimate | plate effect | layout | position ignored | row + column | surface |
| --- | --- | --- | --- | --- | --- |
| difference from control | none | balanced | 0.543 | 0.585 | 0.552 |
| difference from control | none | random | 0.574 | 0.646 | 0.594 |
| difference from control | none | border controls | 0.555 | - | 0.677 |
| difference from control | none | in order | 0.562 | - | - |
| log10 EC50 | none | balanced | 0.088 | - | 0.090 |
| log10 EC50 | none | random | 0.087 | - | 0.090 |
| log10 EC50 | none | border controls | 0.093 | - | 0.096 |
| log10 EC50 | none | in order | 0.094 | - | 0.122 |
| difference from control | gradient | balanced | 0.643 | 0.600 | 0.562 |
| difference from control | gradient | random | 0.922 | 0.642 | 0.575 |
| difference from control | gradient | border controls | 0.818 | - | 0.670 |
| difference from control | gradient | in order | 2.085 | - | - |
| log10 EC50 | gradient | balanced | 0.138 | - | 0.093 |
| log10 EC50 | gradient | random | 0.157 | - | 0.095 |
| log10 EC50 | gradient | border controls | 0.138 | - | 0.098 |
| log10 EC50 | gradient | in order | 0.289 | - | 0.109 |
| difference from control | bowl | balanced | 0.780 | 0.616 | 0.581 |
| difference from control | bowl | random | 1.056 | 0.647 | 0.592 |
| difference from control | bowl | border controls | 2.444 | - | 0.775 |
| difference from control | bowl | in order | 2.186 | - | - |
| log10 EC50 | bowl | balanced | 0.157 | - | 0.096 |
| log10 EC50 | bowl | random | 0.149 | - | 0.099 |
| log10 EC50 | bowl | border controls | 0.284 | - | 0.103 |
| log10 EC50 | bowl | in order | 0.319 | - | 0.127 |

"-": not computed, or some conditions cannot be told apart from position.

* Adjusting for position matters more than balancing once the layout is at least random. The two
  together come within 4% of the error without any plate effect.
* With a smooth effect, `position=("surface",)` beats separate rows and columns, because it
  spends 5 degrees of freedom instead of 18. Rows and columns are the safer choice when single
  rows or columns misbehave, such as a blocked dispenser channel.
* Over a random layout with the same surface adjustment, balancing gains only 2 to 7% in the
  differences and 0 to 3% in the EC50. Its larger benefit is protection when position is ignored,
  though not for every quantity: the EC50 under a bowl is no better.
* Controls along the border, and conditions in order, cannot be fully rescued by the analysis.
