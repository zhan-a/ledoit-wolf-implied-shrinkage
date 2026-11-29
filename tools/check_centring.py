"""CI gate for TARGETS.md T7.3: centring happens exactly once, in the engine.

A second centring, in the engine or inside an estimator, is invisible to every other test: the
numbers stay plausible. Ambiguity A3 and the estimator hand fixtures both assume estimators centre
nothing.

    python tools/check_centring.py src/covest
"""

import ast
import sys
from pathlib import Path

# exactly one, in the one exported window builder
ALLOWED = {"backtest.py": 1}

# modules that see no return data, listed by name: `frame.sub(frame.mean(), axis=1)` centres columns
# with no axis=0 anywhere, so a narrower pattern would miss a centring in the engine
EXEMPT = {
    "simulation.py": "the DGP centres a vector of normals to build eigenvalues, never a return window",
}


# Names assigned from a `.mean(...)` call, so `mu = X.mean(0)` then `X = X - mu` is still caught
def _mean_bound_names(tree: ast.AST) -> dict:
    bound = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)):
            continue
        if value.func.attr != "mean":
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                bound[target.id] = node.lineno
    return bound


# A `.mean(...)` call, or a name previously bound to one
def _is_mean(node: ast.AST, mean_names: dict) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr == "mean"
    return isinstance(node, ast.Name) and node.id in mean_names


# Lines that subtract a mean, directly or through a name bound to one
def centring_sites(tree: ast.AST) -> list[int]:
    mean_names = _mean_bound_names(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            right = node.right
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Sub):
            right = node.value
        else:
            continue
        if _is_mean(right, mean_names):
            found.append(node.lineno)
    # pandas' .sub(frame.mean(...)) reads the same way, and takes the name form too
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "sub":
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                if _is_mean(arg, mean_names):
                    found.append(node.lineno)
    return sorted(set(found))


def check(paths) -> list[str]:
    problems = []
    for path in sorted(paths):
        name = Path(path).name
        if name in EXEMPT:
            continue
        tree = ast.parse(Path(path).read_text())
        sites = centring_sites(tree)
        allowed = ALLOWED.get(name, 0)
        if len(sites) != allowed:
            problems.append(
                f"{path}: {len(sites)} centring site(s) at lines {sites}, expected {allowed}. "
                "T7.3 allows exactly one, in the engine's window builder."
            )
    return problems


def main(argv) -> int:
    roots = [Path(a) for a in argv[1:]] or [Path("src/covest")]
    files = [p for root in roots for p in (root.rglob("*.py") if root.is_dir() else [root])]
    problems = check(files)
    for line in problems:
        print(line)
    if problems:
        return 1
    checked = [f for f in files if Path(f).name not in EXEMPT]
    print(f"ok: one centring site in the engine, none in the other {len(checked) - 1} of "
          f"{len(checked)} checked module(s); {len(files) - len(checked)} exempt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
