// End-to-end test of the browser app's Python half, in real WebAssembly.
//
// Runs the exact bootstrap sequence app.js uses — same Pyodide version, same
// wheel, same `deps=False` install, same bootstrap.py — against a locally
// served copy of the built bundle. What it is really guarding is that the
// package still imports and works with *no* base `discopt` and *no* jax, which
// no other test can check honestly: on a developer machine and in normal CI
// both are installed.
//
//   uv run python scripts/build_web_app.py -o docs/_build/web
//   cd web && npm ci && node test-wasm.mjs ../docs/_build/web
//
// Requires network access on first run (Pyodide fetches numpy/scipy wheels from
// the CDN and openpyxl from PyPI; both are then cached in node_modules).

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { loadPyodide } from "pyodide";

const APP = path.resolve(process.argv[2] ?? "../docs/_build/web");
const wheelName = JSON.parse(fs.readFileSync(`${APP}/wheels/manifest.json`, "utf8")).wheel;

const say = (m) => console.log(m);
// Pyodide errors carry the whole asm bundle in .stack; keep only what reads.
const clean = (e) =>
  String(e?.message ?? e)
    .split("\n")
    .filter((l) => l.length < 300)
    .slice(0, 12)
    .join("\n");

for (const evt of ["uncaughtException", "unhandledRejection"]) {
  process.on(evt, (e) => {
    console.error(`FATAL:\n${clean(e)}`);
    process.exit(1);
  });
}

// Serve the bundle over HTTP, the way the browser fetches it.
const MIME = { ".whl": "application/octet-stream", ".json": "application/json" };
const server = http.createServer((req, res) => {
  const rel = decodeURIComponent(new URL(req.url, "http://x").pathname).replace(/^\/+/, "");
  const file = path.join(APP, rel);
  if (!file.startsWith(APP) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404).end("not found");
    return;
  }
  res.writeHead(200, { "content-type": MIME[path.extname(file)] ?? "text/plain" });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const BASE = `http://127.0.0.1:${server.address().port}`;

say("booting pyodide…");
const pyodide = await loadPyodide();
say(`  ${(await pyodide.runPythonAsync("import sys; sys.version.split()[0]"))}`);

say("loading numpy, scipy, sympy, micropip…");
await pyodide.loadPackage(["micropip", "numpy", "scipy", "sympy"]);

say(`installing openpyxl + ${wheelName} (deps=False)…`);
pyodide.globals.set("_wheel_url", `${BASE}/wheels/${wheelName}`);
await pyodide.runPythonAsync(`
import micropip
await micropip.install("openpyxl")
await micropip.install(_wheel_url, deps=False)
`);
pyodide.globals.delete("_wheel_url");

say("running bootstrap.py…");
pyodide.FS.mkdirTree("/work");
await pyodide.runPythonAsync(fs.readFileSync(`${APP}/bootstrap.py`, "utf8"));

/** Call a bootstrap.py entry point and unwrap its JSON. */
const call = (fn, ...args) => {
  const py = pyodide.globals.get(fn);
  const raw = py(...args);
  py.destroy();
  const out = JSON.parse(raw);
  if (!out.ok) throw new Error(`${fn}: ${out.error}\n${out.detail ?? ""}`);
  return out;
};

let failures = 0;
const check = (label, fn) => {
  try {
    fn();
    say(`  PASS  ${label}`);
  } catch (e) {
    failures++;
    say(`  FAIL  ${label}\n        ${clean(e).split("\n").slice(0, 6).join("\n        ")}`);
  }
};

say("\n── environment ──");
const env = call("environment");
say(`  discopt-doe ${env.discopt_doe} · python ${env.python} · numpy ${env.numpy} · scipy ${env.scipy}`);

say("\n── the heavy dependencies really are absent ──");
check("jax is not importable", () => {
  const r = pyodide.runPython(
    'import importlib.util\n"present" if importlib.util.find_spec("jax") else "absent"',
  );
  if (r !== "absent") throw new Error(`jax reported ${r}`);
});
check("discopt.estimate is not importable", () => {
  const r = pyodide.runPython(`
import importlib.util
try:
    found = importlib.util.find_spec("discopt.estimate") is not None
except Exception:
    found = False
"present" if found else "absent"
`);
  if (r !== "absent") throw new Error(`discopt.estimate reported ${r}`);
});

say("\n── template catalogue ──");
const { groups } = call("describe_templates");
const names = groups.flatMap((g) => g.templates.map((t) => t.name));
check(`${names.length} templates offered`, () => {
  for (const need of [
    "symbolic",
    "latin-hypercube",
    "central-composite",
    "box-behnken",
    "factorial-2level",
    "supersaturated",
    "response-surface-2d",
  ]) {
    if (!names.includes(need)) throw new Error(`missing ${need}`);
  }
});

say("\n── design generation ──");
const bounds = (...ns) => ns.map(([name, low, high]) => ({ name, low, high }));
const CASES = [
  [
    "box-behnken",
    { factors: bounds(["T", 300, 400], ["P", 1, 5], ["F", 0.1, 2]), center_points: 3,
      response: "yield" },
    15,
  ],
  [
    "central-composite",
    { factors: bounds(["a", 0, 1], ["b", 0, 1]), center_points: 4, alpha: "rotatable" },
    12,
  ],
  [
    "doehlert",
    { factors: bounds(["T", 300, 400], ["P", 1, 5]), center_points: 3, basis: "quadratic" },
    9,
  ],
  ["latin-hypercube", { factors: bounds(["x", 0, 10], ["z", 0, 10]), n: 12, basis: "linear" }, 12],
  ["latin-hypercube", { factors: bounds(["x", 0, 10], ["z", 0, 10]), n: 9, optimize: "maxpro" }, 9],
  ["maxpro", { factors: bounds(["x", 0, 10], ["z", 0, 10], ["w", 1, 2]), n: 10 }, 10],
  ["maxpro", { factors: bounds(["x", 0, 10], ["z", 0, 10]), n: 8, latin: true }, 8],
  [
    "uniform",
    { factors: bounds(["x", 0, 10], ["z", 0, 10]), n: 12, n_levels: 4, discrepancy: "mixture" },
    12,
  ],
  [
    "response-surface-2d",
    { factors: bounds(["a", 0, 1], ["b", 0, 1]), n: 8, criterion: "determinant" },
    8,
  ],
  [
    "factorial-2level",
    {
      factors: [
        { name: "A", low: "lo", high: "hi" },
        { name: "B", low: "lo", high: "hi" },
        { name: "C", low: "lo", high: "hi" },
      ],
      replicates: 1,
    },
    8,
  ],
  [
    // Numeric levels arrive from the text boxes as strings ("-1"); they must
    // still count as numeric so centre points are allowed (8 + 3 runs).
    "factorial-2level",
    {
      factors: ["1", "2", "3"].map((name) => ({ name, low: "-1", high: "1" })),
      center_points: 3,
      replicates: 1,
    },
    11,
  ],
  [
    "latin-square",
    {
      factors: [
        { name: "row", levels: "r1,r2,r3" },
        { name: "col", levels: "c1,c2,c3" },
        { name: "treat", levels: "t1,t2,t3" },
      ],
      replicates: 1,
    },
    9,
  ],
  [
    // 22 factors: the default run count is 12 (smallest N with 2N - 2 >= 22).
    "supersaturated",
    {
      factors: Array.from({ length: 22 }, (_, i) => ({ name: `x${i + 1}`, low: "0", high: "10" })),
    },
    12,
  ],
];

for (const [template, spec, expected] of CASES) {
  check(`create ${template} (${expected} runs)`, () => {
    const out = call(
      "create_design",
      JSON.stringify({ template, response: "resp", seed: 0, ...spec }),
    );
    if (out.new_run_ids.length !== expected) {
      throw new Error(`got ${out.new_run_ids.length} runs, expected ${expected}`);
    }
    const bytes = pyodide.FS.readFile(out.file_path);
    if (bytes[0] !== 0x50 || bytes[1] !== 0x4b) throw new Error("output is not a .xlsx (zip)");
  });
}

say("\n── user-defined models (sympy) ──");

const ARRHENIUS = {
  template: "symbolic",
  expression: "k0 * exp(-Ea / (8.314 * T))",
  parameters: [
    { name: "k0", value: 2.0 },
    { name: "Ea", value: 5000.0 },
  ],
  factors: bounds(["T", 300, 500]),
  n: 6,
  response: "rate",
  error: 0.05,
  seed: 0,
};

check("check_model reports the symbolic derivatives", () => {
  const out = call("check_model", JSON.stringify(ARRHENIUS));
  if (out.parameters.join(",") !== "k0,Ea") throw new Error(`params ${out.parameters}`);
  if (out.derivatives.length !== 2) throw new Error("expected two derivatives");
  // d/dk0 of k0*exp(...) drops k0 entirely; d/dEa keeps it.
  const byName = Object.fromEntries(out.derivatives.map((d) => [d.parameter, d.expression]));
  if (byName.k0.includes("k0")) throw new Error(`dy/dk0 still mentions k0: ${byName.k0}`);
  if (!byName.Ea.includes("k0")) throw new Error(`dy/dEa lost k0: ${byName.Ea}`);
});

check("a bad expression is a message, not a crash", () => {
  const py = pyodide.globals.get("check_model");
  const out = JSON.parse(py(JSON.stringify({ ...ARRHENIUS, expression: "k0 * bogus" })));
  py.destroy();
  if (out.ok) throw new Error("expected a parse failure");
  if (!/unknown name 'bogus'/.test(out.error)) throw new Error(out.error);
});

check("a hostile expression is refused without executing", () => {
  const py = pyodide.globals.get("check_model");
  const out = JSON.parse(
    py(JSON.stringify({ ...ARRHENIUS, expression: "__import__('js').fetch('/pwned')" })),
  );
  py.destroy();
  if (out.ok) throw new Error("payload was accepted");
});

check("designs a nonlinear model at its support points", () => {
  const out = call("create_design", JSON.stringify(ARRHENIUS));
  if (out.new_run_ids.length !== 6) throw new Error(`got ${out.new_run_ids.length} runs`);
  if (out.parameter_names.join(",") !== "k0,Ea") throw new Error(`params ${out.parameter_names}`);
  // A 2-parameter D-optimal design collapses onto 2 support points.
  const temps = [...new Set(out.designs.map((d) => Math.round(d.T * 1e6) / 1e6))];
  if (temps.length !== 2) throw new Error(`expected 2 support points, got ${temps}`);
});

check("fits a nonlinear model from a distant starting guess", () => {
  // Truth is well away from the nominal guess the design was centred on.
  pyodide.runPython(`
import math, shutil, openpyxl
shutil.copy("/work/design.xlsx", "/work/upload.xlsx")
TRUE_K0, TRUE_EA = 3.7, 6200.0
book = openpyxl.load_workbook("/work/upload.xlsx")
sheet = book["runs"]
head = [c.value for c in sheet[1]]
col = head.index("rate") + 1
for row in sheet.iter_rows(min_row=2):
    vals = dict(zip(head, [c.value for c in row]))
    if vals.get("run_id") is None:
        continue
    T = float(vals["T"])
    row[col - 1].value = TRUE_K0 * math.exp(-TRUE_EA / (8.314 * T))
book.save("/work/upload.xlsx")
`);
  const { fit } = call("run_fit", "/work/upload.xlsx");
  const got = Object.fromEntries(fit.parameters.map((p) => [p.name, p.estimate]));
  if (Math.abs(got.k0 - 3.7) > 1e-4) throw new Error(`k0 = ${got.k0}, want 3.7`);
  if (Math.abs(got.Ea - 6200.0) > 1e-1) throw new Error(`Ea = ${got.Ea}, want 6200`);
  if (!fit.converged) throw new Error("solver did not converge");
});

say("\n── constraints on the runs ──");

check("a design keeps to its constraints, and the form gets them back", () => {
  const constraints = "cost: A + 2*B <= 12; not together: A, B";
  const out = call(
    "create_design",
    JSON.stringify({
      template: "linear",
      factors: bounds(["A", 0, 10], ["B", 0, 10]),
      n: 6,
      criterion: "determinant",
      constraints,
    }),
  );
  for (const d of out.designs) {
    if (d.A + 2 * d.B > 12 + 1e-4) throw new Error(`over the cost: ${JSON.stringify(d)}`);
    if (Math.min(d.A, d.B) > 0) throw new Error(`A and B together: ${JSON.stringify(d)}`);
  }
  const back = call("design_spec_from_workbook", out.file_path);
  if (back.options.constraints !== constraints) throw new Error(back.options.constraints);
});

check("steps and a hard-to-change factor work here too", () => {
  const spec = {
    template: "linear",
    factors: bounds(["A", 0, 10], ["B", 0, 10]),
    n: 6,
    criterion: "determinant",
    constraints: "A in steps of 3; A hard to change: 3 setups",
  };
  const settings = (out) => {
    for (const d of out.designs) {
      if (Math.abs(d.A / 3 - Math.round(d.A / 3)) > 1e-9) throw new Error(`A = ${d.A}`);
    }
    return out.designs.filter((d, i) => i > 0 && d.A !== out.designs[i - 1].A).length + 1;
  };
  const out = call("create_design", JSON.stringify(spec));
  if (settings(out) > 3) throw new Error(`too many setups: ${JSON.stringify(out.designs)}`);
  // The text the form gets back states the same rules.
  const { constraints } = call("design_spec_from_workbook", out.file_path).options;
  const again = call("create_design", JSON.stringify({ ...spec, constraints }));
  if (settings(again) > 3) throw new Error(`read back as ${constraints}`);
});

say("\n── design targets (no jax: the basis path) ──");

check("a user-defined model designed for one parameter, fewer runs than parameters", () => {
  // One run cannot identify k0 and Ea together, but with a target on Ea the
  // design is built (through the jax-free basis search) and reports honestly.
  const out = call(
    "create_design",
    JSON.stringify({ ...ARRHENIUS, n: 2, criterion: "trace", targets: "Ea", tolerances: "" }),
  );
  if (out.new_run_ids.length !== 2) throw new Error(`got ${out.new_run_ids.length} runs`);
  if (!out.target || out.target.parameters.Ea !== 1) throw new Error("target not stored");
  const prec = out.target_precision;
  if (!prec || !(prec.std_errors.Ea > 0)) throw new Error(`no precision: ${JSON.stringify(prec)}`);
});

check("a linear template designed for its slope puts the runs at the ends", () => {
  const out = call(
    "create_design",
    JSON.stringify({
      template: "polynomial-1d",
      factors: bounds(["x", -1, 1]),
      degree: 2,
      n: 2,
      criterion: "trace",
      targets: "b1",
      tolerances: "b1=0.2",
      response: "y",
      error: 0.1,
      seed: 0,
    }),
  );
  const xs = out.designs.map((d) => d.x).sort((a, b) => a - b);
  if (Math.abs(xs[0] + 1) > 1e-3 || Math.abs(xs[1] - 1) > 1e-3) throw new Error(`runs at ${xs}`);
  if (out.target_precision.ratios.b1 === undefined) throw new Error("no tolerance ratio");
});

check("a targeted linear template reports its target after the fit", () => {
  // Review of PR #53: status rebuilt the Experiment (needs discopt.modeling,
  // absent here), so the target block silently never appeared.
  call(
    "create_design",
    JSON.stringify({
      template: "linear",
      factors: bounds(["x", -1, 1]),
      n: 3,
      criterion: "trace",
      targets: "b1",
      tolerances: "b1=0.5",
      response: "y",
      error: 0.1,
      seed: 0,
    }),
  );
  pyodide.runPython(`
import shutil, openpyxl
shutil.copy("/work/design.xlsx", "/work/upload.xlsx")
book = openpyxl.load_workbook("/work/upload.xlsx")
sheet = book["runs"]
head = [c.value for c in sheet[1]]
col = head.index("y") + 1
for i, row in enumerate(sheet.iter_rows(min_row=2)):
    vals = dict(zip(head, [c.value for c in row]))
    if vals.get("run_id") is None:
        continue
    row[col - 1].value = 1.0 + 2.0 * float(vals["x"]) + 0.01 * i
book.save("/work/upload.xlsx")
`);
  const out = call("run_fit", "/work/upload.xlsx");
  if (!out.target_precision) throw new Error("no target precision after the fit");
  if (!(out.target_precision.std_errors.b1 > 0)) throw new Error("no SE for b1");
});

check("a bad target is a message, not a crash", () => {
  const py = pyodide.globals.get("create_design");
  const out = JSON.parse(py(JSON.stringify({ ...ARRHENIUS, targets: "nope" })));
  py.destroy();
  if (out.ok) throw new Error("expected a refusal");
  if (!/unknown parameter/.test(out.error)) throw new Error(out.error);
});

say("\n── round trip: design → fill → fit → anova ──");
call(
  "create_design",
  JSON.stringify({
    template: "box-behnken",
    factors: bounds(["T", 300, 400], ["P", 1, 5], ["F", 0.1, 2]),
    center_points: 3,
    response: "yield",
    seed: 0,
  }),
);

// Fill the response column from a known quadratic. Box-Behnken is saturated for
// a 3-factor quadratic, so a noise-free fit must recover the coefficients exactly.
const TRUTH = { b0: 5.0, b1: 0.02, b2: -0.5, b3: 1.5, b11: -1e-4, b22: 0.1, b33: -0.3,
                b12: 1e-3, b13: 2e-3, b23: -0.05 };
pyodide.runPython(`
import shutil, openpyxl
shutil.copy("/work/design.xlsx", "/work/upload.xlsx")
TRUE = ${JSON.stringify(TRUTH)}
book = openpyxl.load_workbook("/work/upload.xlsx")
sheet = book["runs"]
head = [c.value for c in sheet[1]]
ycol = head.index("yield") + 1
for row in sheet.iter_rows(min_row=2):
    vals = dict(zip(head, [c.value for c in row]))
    if vals.get("run_id") is None:
        continue
    T, P, F = vals["T"], vals["P"], vals["F"]
    row[ycol - 1].value = (
        TRUE["b0"] + TRUE["b1"] * T + TRUE["b2"] * P + TRUE["b3"] * F
        + TRUE["b11"] * T * T + TRUE["b22"] * P * P + TRUE["b33"] * F * F
        + TRUE["b12"] * T * P + TRUE["b13"] * T * F + TRUE["b23"] * P * F
    )
book.save("/work/upload.xlsx")
`);

check("inspect_workbook reports 15 completed runs", () => {
  const out = call("inspect_workbook", "/work/upload.xlsx");
  if (out.status.n_completed !== 15) throw new Error(`n_completed=${out.status.n_completed}`);
  if (out.rows.length !== 15) throw new Error(`rows=${out.rows.length}`);
});

check("the fit describes the model it fitted, term by term", () => {
  const { model } = call("run_fit", "/work/upload.xlsx");
  if (!model) throw new Error("no model summary");
  if (model.response !== "yield") throw new Error(`response ${model.response}`);
  const terms = Object.fromEntries(model.terms.map((t) => [t.parameter, t.powers]));
  // Every coefficient in TRUTH must be described, and described correctly:
  // b0 is the intercept, b1 a main effect, b11 a square, b12 an interaction.
  for (const name of Object.keys(TRUTH)) {
    if (!(name in terms)) throw new Error(`no term for ${name}`);
  }
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  if (!same(terms.b0, {})) throw new Error(`b0 is ${JSON.stringify(terms.b0)}`);
  if (!same(terms.b1, { T: 1 })) throw new Error(`b1 is ${JSON.stringify(terms.b1)}`);
  if (!same(terms.b22, { P: 2 })) throw new Error(`b22 is ${JSON.stringify(terms.b22)}`);
  if (!same(terms.b13, { T: 1, F: 1 })) throw new Error(`b13 is ${JSON.stringify(terms.b13)}`);
});

check("a user-defined model comes back with its fitted values substituted", () => {
  // /work/design.xlsx is the box-behnken campaign by now, so rebuild the
  // Arrhenius one and fit it again — the point is the substituted expression.
  call("create_design", JSON.stringify(ARRHENIUS));
  pyodide.runPython(`
import math, shutil, openpyxl
shutil.copy("/work/design.xlsx", "/work/arrhenius.xlsx")
book = openpyxl.load_workbook("/work/arrhenius.xlsx")
sheet = book["runs"]
head = [c.value for c in sheet[1]]
col = head.index("rate") + 1
for row in sheet.iter_rows(min_row=2):
    vals = dict(zip(head, [c.value for c in row]))
    if vals.get("run_id") is None:
        continue
    row[col - 1].value = 3.7 * math.exp(-6200.0 / (8.314 * float(vals["T"])))
book.save("/work/arrhenius.xlsx")
`);
  const { model } = call("run_fit", "/work/arrhenius.xlsx");
  if (model.terms !== null) throw new Error("a symbolic model has no basis terms");
  if (!/k0/.test(model.expression)) throw new Error(`expression ${model.expression}`);
  // The fitted form must carry numbers where the parameter names were.
  if (/k0|Ea/.test(model.fitted_expression)) {
    throw new Error(`parameters not substituted: ${model.fitted_expression}`);
  }
  if (!/3\.7/.test(model.fitted_expression)) {
    throw new Error(`expected k0 = 3.7 in ${model.fitted_expression}`);
  }
});

check("fit recovers the known quadratic exactly", () => {
  const { fit } = call("run_fit", "/work/upload.xlsx");
  for (const p of fit.parameters) {
    const want = TRUTH[p.name];
    if (want === undefined) throw new Error(`unexpected parameter ${p.name}`);
    if (Math.abs(p.estimate - want) > 1e-6 * Math.max(1, Math.abs(want))) {
      throw new Error(`${p.name}: got ${p.estimate}, want ${want}`);
    }
  }
  if (!(fit.objective < 1e-15)) throw new Error(`residual ${fit.objective} too large`);
});

check("the fit reports a significance test per coefficient", () => {
  const { fit } = call("run_fit", "/work/upload.xlsx");
  if (!fit.coefficients?.length) throw new Error("no coefficient statistics");
  const byName = Object.fromEntries(fit.coefficients.map((c) => [c.name, c]));
  for (const name of Object.keys(TRUTH)) {
    const c = byName[name];
    if (!c) throw new Error(`no statistics for ${name}`);
    for (const key of ["estimate", "std_error", "t_statistic", "p_value"]) {
      if (!(key in c)) throw new Error(`${name} has no ${key}`);
    }
  }
  // Regression / Residual / Total, and a summary with R².
  const sources = fit.regression_anova.map((r) => r.source);
  for (const need of ["Regression", "Residual"]) {
    if (!sources.includes(need)) throw new Error(`no ${need} row in ${sources}`);
  }
  if (!Number.isFinite(fit.summary.R_squared)) throw new Error("no R² in the summary");
});

check("anova runs", () => {
  const { anova } = call("run_anova", "/work/upload.xlsx", "[]");
  if (anova.n_observations !== 15) throw new Error(`n=${anova.n_observations}`);
  if (!anova.rows.length) throw new Error("no anova rows");
});

say("\n── supersaturated: design → fill → screen ──");

const SS_FACTORS = [
  ...Array.from({ length: 20 }, (_, i) => ({ name: `x${i + 1}`, low: "0", high: "10" })),
  { name: "solvent", low: "toluene", high: "dioxane" },
  { name: "base", low: "K2CO3", high: "Cs2CO3" },
];
check("a supersaturated design reports its efficiency", () => {
  const out = call(
    "create_design",
    JSON.stringify({ template: "supersaturated", factors: SS_FACTORS, response: "yield", seed: 0 }),
  );
  if (Math.abs(out.design_quality.efficiency - 1) > 1e-9) {
    throw new Error(`efficiency ${out.design_quality.efficiency}`);
  }
});
pyodide.runPython(`
import shutil, openpyxl
shutil.copy("/work/design.xlsx", "/work/upload.xlsx")
book = openpyxl.load_workbook("/work/upload.xlsx")
sheet = book["runs"]
head = [c.value for c in sheet[1]]
ycol = head.index("yield")
for i, row in enumerate(sheet.iter_rows(min_row=2)):
    vals = dict(zip(head, [c.value for c in row]))
    if vals.get("run_id") is None:
        continue
    x3 = 1 if float(vals["x3"]) == 10 else -1
    base = 1 if vals["base"] == "Cs2CO3" else -1
    row[ycol].value = 70 + 6 * x3 - 4 * base + 0.3 * ((-1) ** i)
book.save("/work/upload.xlsx")
`);
check("inspect_workbook routes a supersaturated campaign to screening", () => {
  const out = call("inspect_workbook", "/work/upload.xlsx");
  if (!out.screen) throw new Error("screen flag not set");
});
check("run_screen finds the active factors and proposes the confirmation factorial", () => {
  const { screen, confirm } = call("run_screen", "/work/upload.xlsx", "{}");
  const active = [...screen.active].sort().join(",");
  if (active !== "base,x3") throw new Error(`active ${active}`);
  const x3 = screen.effects.find((e) => e.factor === "x3");
  if (Math.abs(x3.effect - 12) > 1) throw new Error(`x3 effect ${x3.effect}`);
  if (confirm?.template !== "factorial-2level") throw new Error("no confirmation spec");
  const names = confirm.factors.map((f) => `${f.name}:${f.low}:${f.high}`).sort().join(" ");
  if (names !== "base:K2CO3:Cs2CO3 x3:0:10") throw new Error(`confirm factors ${names}`);
  if (confirm.options.response !== "yield" || confirm.options.replicates !== 2) {
    throw new Error(`confirm options ${JSON.stringify(confirm.options)}`);
  }
  if (!/ -o confirm\.xlsx$/.test(screen.follow_up_command) || /\/work\//.test(screen.follow_up_command)) {
    throw new Error(`follow-up command ${screen.follow_up_command}`);
  }
});
check("a 5-8 factor confirmation is a 16-run fraction that builds here", () => {
  const names = ["temp", "time", "base", "water", "x5", "x6", "x7"];
  const gens = JSON.parse(
    pyodide.runPython(
      `import json; from discopt.doe.cli import _confirmation_generators; ` +
        `json.dumps(_confirmation_generators(${JSON.stringify(names)}))`,
    ),
  );
  if (gens.join(" ") !== "x5=temp*time*base x6=time*base*water x7=temp*base*water") {
    throw new Error(`generators ${gens}`);
  }
  const out = call(
    "create_design",
    JSON.stringify({
      template: "fractional-factorial",
      factors: names.map((name) => ({ name, low: "0", high: "1" })),
      generators: gens.join(", "),
      replicates: 2,
      response: "y",
      seed: 1,
    }),
  );
  if (out.new_run_ids.length !== 32) throw new Error(`got ${out.new_run_ids.length} runs`);
});
check("fit and anova refuse a supersaturated campaign as messages", () => {
  for (const fn of ["run_fit", "run_anova"]) {
    const py = pyodide.globals.get(fn);
    const out = JSON.parse(py("/work/upload.xlsx"));
    py.destroy();
    if (out.ok || !/screen/.test(out.error)) throw new Error(`${fn}: ${JSON.stringify(out)}`);
  }
});

say("\n── a workbook describes the design that made it ──");

for (const [template, spec, expect] of [
  [
    "central-composite",
    { factors: bounds(["T", 300, 400], ["P", 1, 5]), center_points: 4, alpha: "face" },
    { factors: [{ name: "T", low: 300, high: 400 }], options: { center_points: 4, alpha: "face" } },
  ],
  [
    "latin-square",
    {
      factors: [
        { name: "row", levels: "r1,r2,r3" },
        { name: "col", levels: "c1,c2,c3" },
        { name: "treat", levels: "t1,t2,t3" },
      ],
    },
    { factors: [{ name: "row", levels: "r1, r2, r3" }], options: {} },
  ],
  [
    "factorial-2level",
    {
      factors: [
        { name: "A", low: "lo", high: "hi" },
        { name: "B", low: "lo", high: "hi" },
      ],
      replicates: 2,
    },
    { factors: [{ name: "A", low: "lo", high: "hi" }], options: { replicates: 2 } },
  ],
  [
    "supersaturated",
    { factors: SS_FACTORS, runs: 14 },
    { factors: [{ name: "x1", low: "0", high: "10" }], options: { runs: 14 } },
  ],
]) {
  check(`${template} round-trips into the design form`, () => {
    call("create_design", JSON.stringify({ template, response: "resp", seed: 7, ...spec }));
    const out = call("design_spec_from_workbook", "/work/design.xlsx");
    if (!out.supported) throw new Error(`not supported: ${out.reason}`);
    if (out.template !== template) throw new Error(`template ${out.template}`);
    // The first factor comes back in the style this template's editor uses.
    for (const [key, want] of Object.entries(expect.factors[0])) {
      const got = out.factors[0][key];
      if (String(got) !== String(want)) throw new Error(`factor ${key}: ${got} != ${want}`);
    }
    for (const [key, want] of Object.entries(expect.options)) {
      if (String(out.options[key]) !== String(want)) {
        throw new Error(`option ${key}: ${out.options[key]} != ${want}`);
      }
    }
    if (out.options.response !== "resp") throw new Error(`response ${out.options.response}`);
    if (out.options.seed !== 7) throw new Error(`seed ${out.options.seed}`);
  });
}

check("a user-defined model round-trips with its expression and parameters", () => {
  call("create_design", JSON.stringify(ARRHENIUS));
  const out = call("design_spec_from_workbook", "/work/design.xlsx");
  if (out.expression !== ARRHENIUS.expression) throw new Error(`expression ${out.expression}`);
  // Parameter order fixes the FIM layout, so it has to survive the round trip.
  const names = out.parameters.map((p) => p.name).join(",");
  if (names !== "k0,Ea") throw new Error(`parameters ${names}`);
  if (out.parameters[1].value !== 5000) throw new Error(`Ea = ${out.parameters[1].value}`);
});

say("\n── diagnosing a workbook the analysis cannot use ──");

// Response cells the way a spreadsheet leaves them when things go wrong: a
// formula whose result was never cached (what Numbers/Sheets exports produce,
// and what shows a perfectly good number on screen), a value with a unit
// typed after it, and one left blank.
pyodide.runPython(`
import shutil, openpyxl
shutil.copy("/work/upload.xlsx", "/work/broken.xlsx")
book = openpyxl.load_workbook("/work/broken.xlsx")
sheet = book["runs"]
head = [c.value for c in sheet[1]]
ycol = head.index("yield") + 1
rows = [r for r in sheet.iter_rows(min_row=2) if r[0].value is not None]
rows[0][ycol - 1].value = "=1+2"     # formula, no cached result
rows[1][ycol - 1].value = "3.5 g"    # text, not a number
rows[2][ycol - 1].value = None       # not measured yet
book.save("/work/broken.xlsx")
`);

check("diagnose_workbook tells the three failure modes apart", () => {
  const diag = call("diagnose_workbook", "/work/broken.xlsx");
  if (diag.response !== "yield") throw new Error(`response=${diag.response}`);
  const state = (id) => diag.runs.find((r) => r.run_id === id)?.state;
  if (state(1) !== "formula") throw new Error(`run 1 is ${state(1)}, want formula`);
  if (state(2) !== "text") throw new Error(`run 2 is ${state(2)}, want text`);
  if (state(3) !== "empty") throw new Error(`run 3 is ${state(3)}, want empty`);
  if (state(4) !== "ok") throw new Error(`run 4 is ${state(4)}, want ok`);
  const shown = diag.runs.find((r) => r.run_id === 1).shown;
  if (shown !== "=1+2") throw new Error(`run 1 shows ${shown}`);
  if (diag.runs.some((r) => r.bad_inputs.length)) throw new Error("factors reported as bad");
});

check("diagnose_workbook survives a file inspect_workbook refuses", () => {
  // The uncached formula makes all_runs() raise; the diagnosis is what the
  // page falls back to, so it has to work on exactly that file.
  const py = pyodide.globals.get("inspect_workbook");
  const refused = JSON.parse(py("/work/broken.xlsx"));
  py.destroy();
  if (refused.ok) throw new Error("expected inspect_workbook to refuse the formula");
  if (!/formula/.test(refused.error)) throw new Error(`unexpected message: ${refused.error}`);
  if (!call("diagnose_workbook", "/work/broken.xlsx").runs.length) {
    throw new Error("diagnosis came back empty");
  }
});

check("failures come back as JSON, not as thrown exceptions", () => {
  const py = pyodide.globals.get("create_design");
  const out = JSON.parse(
    py(JSON.stringify({ template: "box-behnken", factors: bounds(["a", 0, 1], ["b", 0, 1]) })),
  );
  py.destroy();
  if (out.ok) throw new Error("a 2-factor Box-Behnken should have been rejected");
  if (!/3 to 5 factors/.test(out.error)) throw new Error(`unexpected message: ${out.error}`);
});

say("\n── Doehlert: move the design, add a factor ──");
check("a Doehlert campaign moves onto its best run and carries the shared runs over", () => {
  call(
    "create_design",
    JSON.stringify({
      template: "doehlert",
      factors: bounds(["T", 300, 400], ["P", 1, 5]),
      center_points: 1,
      response: "y",
      seed: 0,
    }),
  );
  pyodide.runPython(`
import shutil, openpyxl
shutil.copy("/work/design.xlsx", "/work/doehlert.xlsx")
book = openpyxl.load_workbook("/work/doehlert.xlsx")
sheet = book["runs"]
head = [c.value for c in sheet[1]]
ycol = head.index("y") + 1
for row in sheet.iter_rows(min_row=2):
    vals = dict(zip(head, [c.value for c in row]))
    if vals.get("run_id") is None:
        continue
    row[ycol - 1].value = 100 - (vals["T"] - 420) ** 2 / 100 - (vals["P"] - 3) ** 2
book.save("/work/doehlert.xlsx")
`);
  const out = call(
    "doehlert_next",
    "/work/doehlert.xlsx",
    JSON.stringify({ operation: "shift", to_best: "max", source_name: "my run.xlsx" }),
  );
  if (out.new_center.T !== 400 || out.new_center.P !== 3) {
    throw new Error(`moved to ${JSON.stringify(out.new_center)}`);
  }
  if (out.reused_measured !== 4 || out.new_run_ids.length !== 3) {
    throw new Error(`reused ${out.reused_measured}, new ${out.new_run_ids.length}`);
  }
  if (out.download_name !== "my_run-shifted.xlsx") throw new Error(out.download_name);
  const s = call("inspect_workbook", out.file_path).status;
  if (s.n_completed !== 4 || s.n_total !== 7) throw new Error(JSON.stringify(s));
});

check("a factor is added with every old run reused", () => {
  const out = call(
    "doehlert_next",
    "/work/doehlert.xlsx",
    JSON.stringify({ operation: "add-factor", factor: { name: "F", low: 0.1, high: 2 } }),
  );
  if (out.reused_measured !== 7 || out.new_run_ids.length !== 6) {
    throw new Error(`reused ${out.reused_measured}, new ${out.new_run_ids.length}`);
  }
  if (out.n_parameters !== 10) throw new Error(`n_parameters ${out.n_parameters}`);
});

check("a follow-up that cannot be built says why", () => {
  const py = pyodide.globals.get("doehlert_next");
  const raw = py(
    "/work/doehlert.xlsx",
    JSON.stringify({ operation: "add-factor", factor: { name: "T", low: 0, high: 1 } }),
  );
  py.destroy();
  const out = JSON.parse(raw);
  if (out.ok || !/already in the design/.test(out.error)) throw new Error(raw);
});

server.close();
say(`\n${failures === 0 ? "ALL CHECKS PASSED" : `${failures} CHECK(S) FAILED`}`);
process.exit(failures === 0 ? 0 : 1);
