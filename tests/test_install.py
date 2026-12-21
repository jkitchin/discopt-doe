"""Tests for the skill installer (discopt-doe-install-skill)."""

import re
from pathlib import Path

import pytest

from discopt.doe.install import SKILL_NAME, install_skill, main

pytestmark = pytest.mark.smoke

EXPECTED_AGENTS = {
    "doe-expert.md",
    "estimability-expert.md",
    "identifiability-expert.md",
    "model-discrimination-expert.md",
}
EXPECTED_REFERENCES = {"workbook-cli.md", "classical-designs.md"}


def test_install_writes_skill_and_agents(tmp_path):
    installed = install_skill(tmp_path)
    skill = tmp_path / "skills" / SKILL_NAME / "SKILL.md"
    assert skill.exists()
    assert skill.read_text().startswith("---")
    agent_names = {p.name for p in (tmp_path / "agents").glob("*.md")}
    assert agent_names == EXPECTED_AGENTS
    assert len(installed) == 1 + len(EXPECTED_REFERENCES) + len(EXPECTED_AGENTS)


def test_install_writes_the_reference_files_the_skill_names(tmp_path):
    install_skill(tmp_path)
    skill_dir = tmp_path / "skills" / SKILL_NAME
    refs = {p.name for p in (skill_dir / "references").glob("*.md")}
    assert refs == EXPECTED_REFERENCES
    # Every references/<file>.md the installed skill points to is installed.
    named = set(re.findall(r"references/([\w.-]+\.md)", (skill_dir / "SKILL.md").read_text()))
    assert named == EXPECTED_REFERENCES
    for name in named:
        assert (skill_dir / "references" / name).read_text().startswith("# ")


def test_install_is_idempotent_without_force(tmp_path, capsys):
    install_skill(tmp_path)
    skill = tmp_path / "skills" / SKILL_NAME / "SKILL.md"
    skill.write_text("locally edited")
    installed = install_skill(tmp_path)  # no force: must not overwrite
    assert installed == []
    assert skill.read_text() == "locally edited"
    assert "already installed" in capsys.readouterr().out


def test_force_overwrites(tmp_path):
    install_skill(tmp_path)
    skill = tmp_path / "skills" / SKILL_NAME / "SKILL.md"
    skill.write_text("locally edited")
    install_skill(tmp_path, force=True)
    assert skill.read_text().startswith("---")


def test_main_project_scope(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["--project"]) == 0
    assert (tmp_path / ".claude" / "skills" / SKILL_NAME / "SKILL.md").exists()
    assert (tmp_path / ".claude" / "agents" / "doe-expert.md").exists()


# knowhow / npx skills discover skills/<name>/SKILL.md and agents/*.md at the repo
# root; those are symlinks to the packaged files, so the two can never drift.
_REPO = Path(__file__).resolve().parents[1]
_PKG_SKILL = _REPO / "src" / "discopt" / "doe" / "skill"


@pytest.mark.skipif(not (_REPO / "skills").is_dir(), reason="not a source checkout")
def test_repo_layout_links_to_packaged_skill():
    skill = _REPO / "skills" / SKILL_NAME / "SKILL.md"
    assert skill.resolve() == (_PKG_SKILL / f"{SKILL_NAME}.md").resolve()
    agents = {p.name: p.resolve() for p in (_REPO / "agents").glob("*.md")}
    assert set(agents) == EXPECTED_AGENTS
    for name, target in agents.items():
        assert target == (_PKG_SKILL / "agents" / name).resolve()
    # Reference files are file symlinks (knowhow skips directory symlinks).
    refs = _REPO / "skills" / SKILL_NAME / "references"
    assert not refs.is_symlink()
    linked = {p.name: p.resolve() for p in refs.glob("*.md")}
    assert set(linked) == EXPECTED_REFERENCES
    for name, target in linked.items():
        assert target == (_PKG_SKILL / "references" / name).resolve()
    # exactly one SKILL.md, so knowhow sees no duplicate skill
    found = [*(_REPO / "skills").rglob("SKILL.md"), *(_REPO / "src").rglob("SKILL.md")]
    assert found == [skill]
