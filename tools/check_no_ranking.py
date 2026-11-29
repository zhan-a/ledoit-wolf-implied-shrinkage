"""CI gate for TARGETS.md T7.10: no test may rank or order a metrics frame.

The backtest is INFRASTRUCTURE: no test may assert that shrinkage beats the sample covariance on
Sharpe, or sort strategies by risk and check the order. Sorting by the key tuple is allowed; sorting
by a metric is not.

    python tools/check_no_ranking.py tests
"""

import ast
import sys
from pathlib import Path

ORDERING = {"sort_values", "rank", "idxmax", "idxmin", "nlargest", "nsmallest", "argsort", "argmax", "argmin"}

# the reported metrics of TARGETS.md 9.4 to 9.7
METRICS = {
    "sd_ann_excess", "sd_ann_net", "sharpe_ann", "turnover_mean", "turnover",
    "gross_leverage_mean", "gross_leverage_max", "gross_leverage",
    "condition_number_median", "condition_number", "intensity_mean", "intensity",
    "w_max_mean", "return_net", "return_excess",
}

# T7.10's exceptions: T7.4's strategy-set test and T9.2's differs-from tests
EXEMPT = {
    "test_the_realised_strategy_set_equals_the_declared_set",
    "test_const_corr_differs_from_identity_target",
    "test_the_two_targets_differ_structurally_not_just_numerically",
}


def _strings(node: ast.AST) -> set[str]:
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def violations(tree: ast.AST, path: str) -> list[str]:
    out = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if func.name in EXEMPT:
            continue
        for node in ast.walk(func):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr not in ORDERING:
                continue
            named = set()
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                named |= _strings(arg)
            # the receiver too: `m["sharpe_ann"].idxmax()` names the metric there and takes no args
            named |= _strings(node.func.value)
            hit = named & METRICS
            if hit:
                out.append(
                    f"{path}:{node.lineno}: {func.name} calls .{node.func.attr}() on "
                    f"{sorted(hit)}, which orders a metric. T7.10 forbids it."
                )
    return out


ORDERING_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def bare_comparisons(tree: ast.AST, path: str) -> list[str]:
    """Metric compared against metric, e.g. m.loc["a", "sharpe_ann"] > m.loc["b", "sharpe_ann"].

    Requires a metric name on both sides, so comparing one metric against a constant bound stays
    legal.
    """
    out = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or func.name in EXEMPT:
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(op, ORDERING_OPS) for op in node.ops):
                continue
            sides = [node.left, *node.comparators]
            naming = [s for s in sides if _strings(s) & METRICS]
            if len(naming) >= 2:
                hit = sorted(set().union(*(_strings(s) & METRICS for s in naming)))
                out.append(
                    f"{path}:{node.lineno}: {func.name} orders {hit} against each other. "
                    "T7.10 forbids it; comparing a metric to a fixed bound is fine."
                )
    return out


def check(paths) -> list[str]:
    problems = []
    for path in sorted(paths):
        tree = ast.parse(Path(path).read_text())
        problems += violations(tree, str(path))
        problems += bare_comparisons(tree, str(path))
    return problems


def main(argv) -> int:
    roots = [Path(a) for a in argv[1:]] or [Path("tests")]
    files = [p for root in roots for p in (root.rglob("test_*.py") if root.is_dir() else [root])]
    problems = check(files)
    for line in problems:
        print(line)
    if problems:
        return 1
    print(f"ok: no metric ordering in {len(files)} test module(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
