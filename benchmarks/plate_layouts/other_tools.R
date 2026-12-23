# Layouts from designit and blocksdesign for compare_tools.py.
#   Rscript other_tools.R OUTDIR TOOL PROBLEM
suppressPackageStartupMessages({library(blocksdesign); library(designit)})
args <- commandArgs(TRUE)
out <- args[1]; tool <- args[2]; prob <- args[3]
problems <- list(
  "8 x 12"        = list(n = 8,  r = 12, ref = 0,  R = 8,  C = 12, P = 1, seeds = 3),
  "20 x 4 + 16"   = list(n = 20, r = 4,  ref = 16, R = 8,  C = 12, P = 1, seeds = 3),
  "24 x 12, 3 plates" = list(n = 24, r = 12, ref = 0, R = 8, C = 12, P = 3, seeds = 3),
  "88 x 4 + 32"   = list(n = 88, r = 4,  ref = 32, R = 16, C = 24, P = 1, seeds = 2))
q <- problems[[prob]]
trt <- c(rep(sprintf("t%02d", seq_len(q$n)), q$r), rep("ref", q$ref))
slots <- expand.grid(column = seq_len(q$C), row = seq_len(q$R), plate = seq_len(q$P))
for (seed in seq_len(q$seeds)) {
  set.seed(seed)
  t0 <- proc.time()[["elapsed"]]
  if (tool == "blocksdesign") {
    # Additive rows and columns (within plates), so no weight on their interaction.
    b <- if (q$P == 1) data.frame(row = factor(slots$row), column = factor(slots$column)) else
      data.frame(plate = factor(slots$plate), row = factor(paste(slots$plate, slots$row)),
                 column = factor(paste(slots$plate, slots$column)))
    d <- design(factor(trt), b, weighting = 0, seed = seed)$Design
    key <- function(x) as.integer(sub(".* ", "", as.character(x)))
    res <- data.frame(plate = if (q$P == 1) 1 else as.integer(as.character(d$plate)),
                      row = key(d$row), column = key(d$column), trt = as.character(d$treatments))
  } else {
    dims <- if (q$P == 1) c(row = q$R, column = q$C) else c(plate = q$P, row = q$R, column = q$C)
    bc <- BatchContainer$new(dimensions = dims)
    bc <- assign_random(bc, samples = data.frame(id = seq_along(trt), trt = trt))
    if (q$P == 1) {
      anneal <- tool == "designit (annealing)"
      bc <- optimize_design(bc,
        scoring = mk_plate_scoring_functions(bc, row = "row", column = "column", group = "trt"),
        max_iter = 10000, quiet = TRUE,
        acceptance_func = if (anneal) mk_simanneal_acceptance_func() else designit:::accept_strict_improvement)
    } else {
      bc <- optimize_multi_plate_design(bc, across_plates_variables = "trt",
        within_plate_variables = "trt", plate = "plate", row = "row", column = "column",
        max_iter = 5000, quiet = TRUE)
    }
    s <- as.data.frame(bc$get_samples())
    res <- data.frame(plate = if (q$P == 1) 1 else s$plate, row = s$row, column = s$column,
                      trt = s$trt)
  }
  res$seconds <- proc.time()[["elapsed"]] - t0
  write.csv(res, file.path(out, paste0(tool, "__", prob, "__", seed, ".csv")), row.names = FALSE)
}
