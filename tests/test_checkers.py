# TARGETS.md 9.11's gates: one centring site (T7.3), no metric ordering (T7.10)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_centring  # noqa: E402
import check_no_ranking  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_the_package_has_exactly_one_centring_site():
    assert check_centring.check(sorted((ROOT / "src" / "covest").rglob("*.py"))) == []


def test_no_test_module_orders_a_metric():
    assert check_no_ranking.check(sorted((ROOT / "tests").rglob("test_*.py"))) == []


def test_a_second_centring_site_is_caught(tmp_path):
    bad = tmp_path / "estimators.py"
    bad.write_text("def f(X):\n    return X - X.mean(axis=0)\n")
    problems = check_centring.check([bad])
    assert len(problems) == 1 and "expected 0" in problems[0]


def test_centring_via_pandas_sub_is_caught(tmp_path):
    # the spelling with no axis=0, so the checker does not key on axis=0
    bad = tmp_path / "implied.py"
    bad.write_text("def f(frame):\n    return frame.sub(frame.mean(), axis=1)\n")
    assert len(check_centring.check([bad])) == 1


def test_the_engines_single_site_is_required_not_merely_allowed(tmp_path):
    empty = tmp_path / "backtest.py"
    empty.write_text("def run():\n    return 1\n")
    problems = check_centring.check([empty])
    assert len(problems) == 1 and "expected 1" in problems[0]


def test_ranking_a_metric_is_caught(tmp_path):
    bad = tmp_path / "test_bad.py"
    bad.write_text('def test_x(m):\n    return m.sort_values("sharpe_ann")\n')
    assert len(check_no_ranking.check([bad])) == 1


def test_idxmax_on_a_metric_is_caught(tmp_path):
    bad = tmp_path / "test_bad.py"
    bad.write_text('def test_x(m):\n    return m["sd_ann_excess"].idxmax()\n')
    assert len(check_no_ranking.check([bad])) == 1


def test_sorting_by_the_key_tuple_is_allowed(tmp_path):
    ok = tmp_path / "test_ok.py"
    ok.write_text('def test_x(m):\n    return m.sort_values(["universe", "variant", "date"])\n')
    assert check_no_ranking.check([ok]) == []
