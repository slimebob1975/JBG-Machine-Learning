"""303n (asked 2026-12-04): the README rewritten for the web GUI: what the
application does, the work order, how a training run works, installation,
configuration, starting and deploying, resource use, privacy, testing,
troubleshooting, a short section on the retiring Voilà interface, and the
sources of inspiration and libraries it builds on. No development history."""
import re
from pathlib import Path

import test_readme_current_product_171 as readme_171

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_earlier_readme_checks_hold():
    # Outside the gate's groups: run here so the gate keeps them.
    readme_171.test_readme_is_current_product_guide_not_numbered_revision_history()
    readme_171.test_readme_documents_current_persistence_and_log_privacy_contracts()


def test_every_repository_path_named_exists():
    names = set(re.findall(r"`((?:src|docs|scripts|tests|\.github)/[^`<>\s]*)`", README))
    names |= set(re.findall(r"\]\(((?:docs|src|scripts|tests)/[^)\s]+)\)", README))
    names |= {"LICENSE", "constraints-tested.txt", "requirements.txt", "requirements-fastapi.txt",
              "requirements-azure.txt", "requirements-optional-dill.txt", ".env_template",
              "startup.sh", "JBG_SML_GUI.ipynb", "start_application_template.ps1",
              "scripts/start_fastapi_local.ps1", "scripts/run_backend_refactor_tests.ps1",
              "scripts/migrate_metadata_store.py", "scripts/feature_search.py",
              "scripts/check_documentation_privacy.py", "src/JBGServe.py",
              "src/AutomaticClassifier.py", "src/JBGFastAPIServer.py", "src/JBGWebUI.py"}
    assert len(names) > 20
    for name in sorted(names):
        assert (ROOT / name.rstrip("/")).exists(), name
    for name in names - {"LICENSE"}:
        if "/" not in name and not name.startswith("."):
            assert name in README, name


def test_every_setting_named_is_real():
    template = (ROOT / ".env_template").read_text(encoding="utf-8")
    sources = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "src").glob("*.py"))
    settings = set(re.findall(r"`((?:JBG|DEFAULT)_[A-Z_]+)`", README))
    assert {"DEFAULT_N_JOBS_DESIRED", "JBG_DATA_ROOT", "JBG_AUTHENTICATION",
            "JBG_METADATA_CATALOG", "JBG_LOG_SENSITIVE_DATA"} <= settings   # 303o: new names
    for name in settings:
        assert f"\n{name}=" in template or f'"{name}"' in sources, name


def test_the_counts_match_the_code():
    from JBGMeta import Algorithm, Oversampling, Preprocess, Reduction, Undersampling
    assert 45 <= len(list(Algorithm)) <= 55                       # "about fifty"
    # Each list includes its "none" choice.
    assert (len(list(Preprocess)) - 1, len(list(Oversampling)) - 1,
            len(list(Undersampling)) - 1, len(list(Reduction)) - 1) == (5, 8, 15, 9)
    assert "six scalers, nine oversampling and sixteen undersampling methods" in README
    assert "ten dimensionality reductions" in README


def test_the_start_and_deployment_lines():
    assert "& .\\scripts\\start_fastapi_local.ps1 -Port 8000" in README
    assert "`python src/JBGServe.py`" in README and "docs/deployment/azure.md" in README
    assert "python -m pip install -r requirements.txt -r requirements-fastapi.txt " \
           "-c constraints-tested.txt" in README
    assert "Dockerfile" not in README


def test_the_voila_section_is_short_and_last_before_the_credits():
    section = README.split("## The Voilà interface")[1].split("## Acknowledgements")[0]
    assert "being retired" in section and len(section.strip().splitlines()) <= 6


def test_the_credits():
    credits = README.split("## Acknowledgements")[1]
    assert "Machine Learning Mastery" in credits and "Jason Brownlee" in credits
    for library in ("scikit-learn", "imbalanced-learn", "CatBoost", "pandas", "FastAPI",
                    "SQLAlchemy", "pyodbc", "skorch", "Flax"):
        assert library in credits, library
    assert "GNU General Public License v3.0" in README
