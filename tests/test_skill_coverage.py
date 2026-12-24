"""The packaged skill and agents must point to every public function.

A new public name in ``discopt.doe.__all__`` has to be mentioned in the skill
(``skill/discopt-doe.md``), its reference files (``skill/references/*.md``) or
one of the agents (``skill/agents/*.md``), or be
added to ``ALLOWLIST`` below with a reason. Without this, the skill drifts
behind the API and Claude never learns that a new function exists.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import discopt.doe as doe

SKILL_DIR = Path(doe.__file__).parent / "skill"
SKILL = SKILL_DIR / "discopt-doe.md"
AGENTS = sorted((SKILL_DIR / "agents").glob("*.md"))
REFERENCES = sorted((SKILL_DIR / "references").glob("*.md"))

# Names that need not be mentioned. Only types belong here: each is the result
# or input type of a function the skill or an agent does describe, and is
# reached through that function, not constructed or looked up by name.
ALLOWLIST = {
    # Result types of the model-based design and analysis functions.
    "DesignCertificate",  # certify_design
    "TargetPrecision",  # Target / target_precision
    "TargetProfile",  # profile_target
    "TargetProfileCheck",  # profile_target
    "MSESubsetResult",  # mse_subset_selection
    "RobustDesignResult",  # robust_optimal_experiment
    "IdentificationReport",  # identification_report
    "ParameterStatistics",  # identification_report
    "LinearDesignResult",  # linear_optimal_design
    "LinearBatchDesignResult",  # linear_batch_design
    "DesignRegion",  # design_region
    "ExchangeDesignResult",  # candidate_exchange_design
    "FDSResult",  # fds_curve
    "ModelBasedRoundResult",  # model_based_optimize_round
    "OptimizationRoundResult",  # optimize_round
    "OptimizationCriterion",  # optimize_round's criterion argument
    "ModelSyntaxError",  # raised by parse_expression / symbolic models
    "DesignConstraint",  # type alias of the inequality-constraint callables
    # Classical-design result types.
    "FactorialDesign",  # factorial_2level_design and the screening designs
    "GeneralFactorialDesign",  # full_factorial_design
    "GeneralizedSubsetDesign",  # generalized_subset_design
    "OrthogonalArrayDesign",  # orthogonal_array_design
    "OrthogonalArrayInfo",  # orthogonal_array_catalog
    "TaguchiDesign",  # taguchi_design
    "TaguchiAnalysis",  # taguchi_analysis
    "LatinDesign",  # latin_square_design
    "BlockedFactorialDesign",  # blocked_factorial_design
    "SplitPlotDesign",  # split_plot_design
    "PlateLayout",  # plate_layout
    "DoseResponse",  # dose_response
    "PlateAnalysis",  # plate_analysis
    "SplitPlotAnovaTable",  # split_plot_anova
    "AliasStructure",  # alias_structure
    "MixtureBoundsCheck",  # check_mixture_bounds
    "AnovaTable",  # anova_report
    "AnovaEffect",  # anova_report
    "LevelMeansTable",  # level_means
    "FactorLevelMeans",  # level_means
    "HalfNormalScores",  # half_normal_scores
    "LenthResult",  # lenth_pse
    "SupersaturatedMetrics",  # supersaturated_metrics
    "LassoScreeningResult",  # lasso_screening
    "CanonicalAnalysis",  # canonical_analysis
    "RidgeAnalysis",  # ridge_analysis
    "StationaryPointCI",  # stationary_point_ci
    "SteepestAscentPath",  # steepest_ascent_path
}


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in [SKILL, *REFERENCES, *AGENTS])


def _mentioned(name: str, text: str) -> bool:
    # A whole-word match that is not an attribute (``.fit`` is not ``fit``).
    return re.search(r"(?<![\w.])" + re.escape(name) + r"(?!\w)", text) is not None


def test_skill_files_exist():
    assert SKILL.is_file()
    assert {p.name for p in AGENTS} >= {
        "doe-expert.md",
        "estimability-expert.md",
        "identifiability-expert.md",
        "model-discrimination-expert.md",
    }


def test_skill_names_only_existing_reference_files():
    named = set(re.findall(r"references/([\w.-]+\.md)", SKILL.read_text(encoding="utf-8")))
    assert named, "the skill body should point to its reference files"
    assert named == {p.name for p in REFERENCES}


def test_every_public_name_is_in_the_skill_or_an_agent():
    text = _skill_text()
    missing = [n for n in doe.__all__ if n not in ALLOWLIST and not _mentioned(n, text)]
    assert not missing, (
        "public names not mentioned in src/discopt/doe/skill/discopt-doe.md, "
        f"skill/references/*.md or skill/agents/*.md (mention them, or allowlist a result type): {missing}"
    )


def test_allowlist_is_current():
    stale = sorted(ALLOWLIST - set(doe.__all__))
    assert not stale, f"allowlisted names no longer in discopt.doe.__all__: {stale}"


@pytest.mark.parametrize("name", sorted(ALLOWLIST))
def test_allowlist_holds_only_types(name):
    obj = getattr(doe, name)
    # Classes, or a typing alias such as DesignConstraint; never a function.
    assert isinstance(obj, type) or not hasattr(obj, "__code__"), name


def test_skill_description_fits_the_spec():
    # The Agent Skills spec caps ``description`` at 1024 characters.
    head = SKILL.read_text(encoding="utf-8").split("---")[1]
    match = re.search(r"^description: >-\n((?:  .*\n)+)", head, re.MULTILINE)
    assert match, "description must be a folded (>-) block"
    description = " ".join(match.group(1).split())
    assert 0 < len(description) <= 1024, len(description)


# ──────────────────────────────────────────────────────────────────
# the CLI surface must be in the skill too
# ──────────────────────────────────────────────────────────────────


def _cli_verbs() -> list[str]:
    """Every ``discopt doe`` verb, nested ones spelled ``plate layout``."""
    import argparse

    from discopt.doe import cli

    root = argparse.ArgumentParser(prog="discopt")
    cli.add_subparser(root.add_subparsers(dest="cmd"))
    top = next(a for a in root._actions if isinstance(a, argparse._SubParsersAction))
    doe_parser = top.choices["doe"]
    verbs_action = next(a for a in doe_parser._actions if isinstance(a, argparse._SubParsersAction))
    verbs: list[str] = []
    for name, parser in verbs_action.choices.items():
        nested = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        if nested and name != "new":
            # ``new``'s own subcommands are the design templates, which
            # test_every_template_name_is_in_the_skill checks by name.
            verbs += [f"{name} {inner}" for inner in nested[0].choices]
        else:
            verbs.append(name)
    return sorted(set(verbs))


def test_every_cli_verb_is_in_the_skill():
    """A verb named nowhere in the skill bundle is one Claude will not offer.

    This checks the body, the reference files and the agents together, as the
    public-name test above does, so a verb documented only in
    ``references/workbook-cli.md`` passes. It catches a verb that reaches none
    of them.
    """
    text = _skill_text()
    missing = [v for v in _cli_verbs() if v not in text]
    assert not missing, f"CLI verbs not named anywhere in the skill: {missing}"


def test_every_template_name_is_in_the_skill():
    """The skill lists the template names so no shell round-trip is needed.

    Thirteen of them (``box-behnken``, ``plackett-burman``, the Scheffe three,
    the Latin squares, ...) were named only by their Python functions, so the
    CLI spelling had to be guessed or looked up.
    """
    text = _skill_text()
    missing = [t for t in doe.TEMPLATE_NAMES if t not in text]
    assert not missing, f"template names not in the skill: {missing}"


# ---------------------------------------------------------------------------
# ``discopt doe --help`` opens with a hand-written list of the verbs. It is the
# first thing a user reads, and it had drifted: the whole ``plate`` verb, the
# headline of its release, was missing from it.
# ---------------------------------------------------------------------------


def test_the_help_text_lists_every_verb() -> None:
    """Read the real parser's description, not the source that writes it."""
    import argparse

    from discopt.doe import cli

    root = argparse.ArgumentParser(prog="discopt")
    cli.add_subparser(root.add_subparsers(dest="cmd"))
    top = next(a for a in root._actions if isinstance(a, argparse._SubParsersAction))
    description = top.choices["doe"].description or ""

    match = re.search(r"Verbs: (.*?)\.\s", description)
    assert match, f"no verb list in the description: {description!r}"
    listed = {v.strip() for v in match.group(1).split(",") if v.strip()}

    # top-level verbs only; `plate layout` and friends are checked elsewhere
    registered = {v.split(" ")[0] for v in _cli_verbs()}
    assert registered - listed == set(), (
        f"verbs missing from `discopt doe --help`: {sorted(registered - listed)}"
    )
    assert listed - registered == set(), (
        f"`discopt doe --help` lists verbs that do not exist: {sorted(listed - registered)}"
    )
