import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_plotting", ROOT / "tools" / "check_plotting.py")
check_plotting = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_plotting)

CLEAN = """
import matplotlib.pyplot as plt
import pandas as pd

def figure8(out):
    df = pd.read_csv("data/derived/prial_grid.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200)
    ax.plot(df["p_times_n"], df["prial"], linewidth=1.5)
    ax.plot(df["p_times_n"], df["analytic_prial"], linewidth=1.0, alpha=0.7)
    ax.set_ylim(0, 100)  # literal-ok: PRIAL is a percentage, axis is fixed by definition
    ax.set_xlabel("p times n", fontsize=9)
    fig.savefig(out, dpi=300)
"""


def kinds(source):
    return {f.kind for f in check_plotting.check_source(Path("fake_plot.py"), source)}


def test_clean_plotting_module_passes():
    assert check_plotting.check_source(Path("fake_plot.py"), CLEAN) == []


def test_non_plotting_module_is_ignored():
    analysis = "import numpy as np\nfrom covest.simulation import simulate_grid\nX = 54.99\n"
    assert check_plotting.check_source(Path("run_reproduction.py"), analysis) == []


def test_catches_hardcoded_data_literal():
    bad = CLEAN.replace(
        'ax.plot(df["p_times_n"], df["prial"], linewidth=1.5)',
        "ax.plot([18, 200, 800], [44.51, 55.04, 54.99], linewidth=1.5)",
    )
    assert "literal" in kinds(bad)


def test_catches_literal_even_in_a_variable():
    bad = CLEAN.replace("def figure8(out):", "def figure8(out):\n    PRIAL_AT_CENTRAL = 54.99")
    assert "literal" in kinds(bad)


def test_catches_analysis_import():
    bad = CLEAN.replace("import pandas as pd", "import pandas as pd\nfrom covest.simulation import simulate_grid")
    assert "analysis" in kinds(bad)


@pytest.mark.parametrize("mod", ["scipy.optimize", "sklearn.covariance", "cvxpy"])
def test_catches_third_party_analysis_imports(mod):
    assert "analysis" in kinds(CLEAN.replace("import pandas as pd", f"import pandas as pd\nimport {mod}"))


def test_catches_figure_computing_its_own_numbers():
    bad = CLEAN.replace(
        '    df = pd.read_csv("data/derived/prial_grid.csv")',
        "    from covest.simulation import simulate_grid\n    df = simulate_grid([(20, 40)])",
    )
    assert "analysis" in kinds(bad)


def test_catches_read_from_outside_derived():
    bad = CLEAN.replace("data/derived/prial_grid.csv", "data/vintage/49_industries.csv")
    assert "source" in kinds(bad)


def test_catches_read_from_repo_root():
    bad = CLEAN.replace("data/derived/prial_grid.csv", "results.csv")
    assert "source" in kinds(bad)


def test_catches_untagged_nonliteral_path():
    bad = CLEAN.replace('pd.read_csv("data/derived/prial_grid.csv")', "pd.read_csv(path)")
    assert "source" in kinds(bad)


def test_nonliteral_path_passes_when_tagged():
    bad = CLEAN.replace(
        'pd.read_csv("data/derived/prial_grid.csv")',
        "pd.read_csv(path)  # derived-ok: caller passes a data/derived path",
    )
    assert "source" not in kinds(bad)


def test_styling_literals_are_not_flagged():
    assert "literal" not in kinds(CLEAN)


def test_tag_suppresses_only_its_own_line():
    bad = CLEAN.replace(
        "    ax.set_xlabel(\"p times n\", fontsize=9)",
        "    ax.axhline(49.3)\n    ax.set_xlabel(\"p times n\", fontsize=9)",
    )
    assert "literal" in kinds(bad)


def test_repository_plotting_code_is_clean():
    findings = []
    for d in ("src", "experiments", "tools", "figures"):
        for f in (ROOT / d).rglob("*.py"):
            findings += check_plotting.check_source(f, f.read_text())
    assert findings == [], "\n".join(str(f) for f in findings)
