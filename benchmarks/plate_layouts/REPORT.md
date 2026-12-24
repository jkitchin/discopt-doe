# Plate layouts: what other tools offer, and what a good layout is worth

## Features

From each project's public documentation, read in December 2026. This says
what they describe; the next section measures the layouts of those that could be run. "-" means that the pages read
do not mention it, not that it is known to be absent.

| | discopt-doe | [PLAID](https://github.com/pharmbio/plaid) | [designit](https://bedapub.github.io/designit/) | [blocksdesign](https://cran.r-project.org/package=blocksdesign) | [platetools](https://github.com/Swarchal/platetools) | [plater](https://docs.ropensci.org/plater/) | [Synthace](https://www.synthace.com/how-we-enable-powerful-experiments) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kind | Python | MiniZinc model | R | R | R | R | commercial |
| Chooses the conditions too | yes | - | - | yes | - | - | yes |
| Layout method | swaps, variance criterion | constraint programming | swaps, annealing | D-optimal, algebraic | - | - | - |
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

## Layouts by other tools

`designit` 0.5.1, `blocksdesign` 4.9 and `wellshuffled` 0.2.1 on the same four problems. PLAID,
COMPD, Synthace and JMP were **not run**.

    Rscript benchmarks/plate_layouts/other_tools.R OUT TOOL PROBLEM
    uv run python benchmarks/plate_layouts/compare_tools.py OUT WELLSHUFFLED_EXECUTABLE

Problems: conditions x wells each, + reference wells; the last is a 384-well plate. The efficiency
is the average variance of a difference between two conditions without position effects, over the
same with rows and columns, or a quadratic surface, estimated for each plate (1 is perfect).
*Touching* counts adjacent wells, diagonals included, with the same content. Means of 3 seeds
(2 for the R tools on 384 wells); times are single-threaded, partly with other jobs on the
machine, so read them as orders of magnitude.

| problem | tool | rows + columns | surface | touching | seconds |
| --- | --- | --- | --- | --- | --- |
| 8 x 12 | blocksdesign | 0.984 | 0.985 | 22.3 | 0.9 |
| 8 x 12 | discopt-doe | 0.984 | 0.998 | 0.0 | 2.3 |
| 8 x 12 | designit (annealing) | 0.970 | 0.991 | 28.0 | 38.4 |
| 8 x 12 | designit | 0.963 | 0.990 | 28.3 | 38.1 |
| 8 x 12 | random | 0.822 | 0.953 | 39.7 | 0.0 |
| 8 x 12 | wellshuffled | 0.810 | 0.936 | 36.7 | 0.3 |
| 20 x 4 + 16 | blocksdesign | 0.864 | 0.949 | 13.3 | 1.2 |
| 20 x 4 + 16 | discopt-doe | 0.859 | 0.988 | 0.0 | 2.5 |
| 20 x 4 + 16 | designit (annealing) | 0.837 | 0.984 | 6.3 | 40.4 |
| 20 x 4 + 16 | designit | 0.831 | 0.983 | 5.3 | 40.7 |
| 20 x 4 + 16 | wellshuffled | 0.772 | 0.937 | 14.3 | 0.2 |
| 20 x 4 + 16 | random | 0.758 | 0.931 | 13.3 | 0.0 |
| 24 x 12, 3 plates | blocksdesign | 0.868 | 0.958 | 18.3 | 2.8 |
| 24 x 12, 3 plates | discopt-doe | 0.865 | 0.986 | 0.0 | 3.8 |
| 24 x 12, 3 plates | designit | 0.852 | 0.979 | 5.3 | 130.8 |
| 24 x 12, 3 plates | random | 0.787 | 0.937 | 39.0 | 0.0 |
| 88 x 4 + 32 | blocksdesign | 0.904 | 0.987 | 11.5 | 3.9 |
| 88 x 4 + 32 | discopt-doe | 0.902 | 0.997 | 0.0 | 10.5 |
| 88 x 4 + 32 | designit (annealing) | 0.893 | 0.996 | 12.0 | 157.8 |
| 88 x 4 + 32 | designit | 0.893 | 0.995 | 9.0 | 157.6 |
| 88 x 4 + 32 | wellshuffled | 0.876 | 0.984 | 22.3 | 0.4 |
| 88 x 4 + 32 | random | 0.869 | 0.983 | 24.3 | 0.0 |

* `blocksdesign` has the best efficiency for rows and columns, by up to 0.6% over discopt-doe. It
  knows nothing of neighbours, and is behind on the surface.
* discopt-doe is best on the surface and is the only one without touching replicates.
* `designit` optimizes its own distance score, not a variance, and was run for its default
  10000 iterations (5000 per step on several plates); longer runs may do better. Its scores accept
  far more general problems than these.
* `wellshuffled` avoids repeating neighbours and edges *from plate to plate*. That is another goal,
  and on one plate it is close to a random layout, as expected.
* This comparison is not neutral. The measures are the ones that `plate_layout` minimizes, and its
  last step, which minimizes the variance directly, was added after a first run in which
  `blocksdesign` was ahead by up to 2.9% for rows and columns.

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
| difference from control | none | balanced | 0.539 | 0.574 | 0.541 |
| difference from control | none | random | 0.574 | 0.646 | 0.594 |
| difference from control | none | border controls | 0.553 | - | 0.687 |
| difference from control | none | in order | 0.562 | - | - |
| log10 EC50 | none | balanced | 0.087 | - | 0.088 |
| log10 EC50 | none | random | 0.087 | - | 0.090 |
| log10 EC50 | none | border controls | 0.089 | - | 0.092 |
| log10 EC50 | none | in order | 0.094 | - | 0.121 |
| difference from control | gradient | balanced | 0.651 | 0.605 | 0.558 |
| difference from control | gradient | random | 0.922 | 0.642 | 0.575 |
| difference from control | gradient | border controls | 0.807 | - | 0.723 |
| difference from control | gradient | in order | 2.085 | - | - |
| log10 EC50 | gradient | balanced | 0.138 | - | 0.094 |
| log10 EC50 | gradient | random | 0.157 | - | 0.095 |
| log10 EC50 | gradient | border controls | 0.133 | - | 0.094 |
| log10 EC50 | gradient | in order | 0.291 | - | 0.109 |
| difference from control | bowl | balanced | 0.793 | 0.625 | 0.594 |
| difference from control | bowl | random | 1.056 | 0.647 | 0.592 |
| difference from control | bowl | border controls | 2.442 | - | 0.812 |
| difference from control | bowl | in order | 2.186 | - | - |
| log10 EC50 | bowl | balanced | 0.154 | - | 0.092 |
| log10 EC50 | bowl | random | 0.149 | - | 0.099 |
| log10 EC50 | bowl | border controls | 0.289 | - | 0.098 |
| log10 EC50 | bowl | in order | 0.317 | - | 0.132 |

"-": not computed, or some conditions cannot be told apart from position.

* Adjusting for position matters more than balancing once the layout is at least random. The two
  together come within about 6% of the error without any plate effect.
* With a smooth effect, `position=("surface",)` beats separate rows and columns, because it
  spends 5 degrees of freedom instead of 18. Rows and columns are the safer choice when single
  rows or columns misbehave, such as a blocked dispenser channel.
* Over a random layout with the same surface adjustment, balancing gains 0 to 9% in the
  differences and 1 to 7% in the EC50. It gains nothing for the differences under the bowl, which
  the surface does not reproduce. Its larger benefit is protection when position is ignored,
  though not for every quantity: the EC50 under a bowl is no better.
* Controls along the border, and conditions in order, cannot be fully rescued by the analysis.
