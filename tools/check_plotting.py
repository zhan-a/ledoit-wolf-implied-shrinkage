"""A plotting module is any file importing matplotlib. Three defects:

    literal   a numeric literal that is not styling, an index, or tagged
    analysis  an estimator/solver import or call inside plotting code
    source    a data read from anywhere but data/derived/

    python tools/check_plotting.py [paths...]

Tag a kept literal with a reason:  ax.set_ylim(0, 100)  # literal-ok: PRIAL is a percent
"""

import ast
import sys
from pathlib import Path

DERIVED = "data/derived/"

STYLE_KWARGS = frozenset(
    """figsize dpi linewidth lw markersize ms markeredgewidth mew alpha fontsize labelsize
    titlesize s size pad labelpad rotation ncol ncols nrow nrows zorder capsize elinewidth
    width height bottom top left right wspace hspace bins levels aspect linespacing
    borderpad handlelength columnspacing framealpha shrink fraction va ha x y""".split()
)

STYLE_CALLS = frozenset(
    """subplots subplot add_subplot figure set_size_inches subplots_adjust tight_layout
    set_position gridspec GridSpec add_gridspec margins set_dpi""".split()
)

ANALYSIS_MODULES = ("scipy", "sklearn", "cvxpy", "osqp", "statsmodels")
ANALYSIS_COVEST = ("estimators", "simulation", "optimize", "implied", "backtest", "data")
READERS = frozenset(
    "read_csv read_parquet read_table read_json read_pickle load loadtxt genfromtxt open".split()
)


class Finding:
    def __init__(self, path, line, kind, message):
        self.path, self.line, self.kind, self.message = path, line, kind, message

    def __str__(self):
        return f"{self.path}:{self.line}: [{self.kind}] {self.message}"


def _tagged(source_lines, lineno, tag):
    if 0 < lineno <= len(source_lines):
        return tag in source_lines[lineno - 1]
    return False


def _is_index_context(node, parents):
    parent = parents.get(id(node))
    if isinstance(parent, (ast.Subscript, ast.Slice, ast.Index)):
        return True
    if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name):
        if parent.func.id == "range":
            return True
    return False


def _style_context(node, parents):
    parent = parents.get(id(node))
    if isinstance(parent, ast.keyword) and parent.arg in STYLE_KWARGS:
        return True
    if isinstance(parent, ast.Tuple):
        grand = parents.get(id(parent))
        if isinstance(grand, ast.keyword) and grand.arg in STYLE_KWARGS:
            return True
        parent = grand
    if isinstance(parent, ast.Call):
        name = parent.func.attr if isinstance(parent.func, ast.Attribute) else getattr(parent.func, "id", "")
        if name in STYLE_CALLS:
            return True
    return False


# A plotting module imports matplotlib; mentioning it in a string does not count
def is_plotting_module(tree):
    return any(
        (isinstance(n, ast.Import) and any(a.name.split(".")[0] == "matplotlib" for a in n.names))
        or (isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "matplotlib")
        for n in ast.walk(tree)
    )


# Findings for one file; [] for a non-plotting file
def check_source(path, source):
    tree = ast.parse(source, filename=str(path))
    lines = source.splitlines()

    if not is_plotting_module(tree):
        return []

    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    found = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root in ANALYSIS_MODULES:
                    found.append(Finding(path, node.lineno, "analysis", f"imports {a.name}"))
                if root == "covest" and any(m in a.name.split(".") for m in ANALYSIS_COVEST):
                    found.append(Finding(path, node.lineno, "analysis", f"imports {a.name}"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if root in ANALYSIS_MODULES:
                found.append(Finding(path, node.lineno, "analysis", f"imports from {mod}"))
            if root == "covest" and any(m in mod.split(".") for m in ANALYSIS_COVEST):
                found.append(Finding(path, node.lineno, "analysis", f"imports from {mod}"))

        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in READERS and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if DERIVED not in arg.value.replace("\\", "/"):
                        found.append(
                            Finding(path, node.lineno, "source", f"reads {arg.value!r}, not under {DERIVED}")
                        )
                elif not _tagged(lines, node.lineno, "derived-ok"):
                    found.append(
                        Finding(
                            path,
                            node.lineno,
                            "source",
                            f"{name}() path is not a literal; tag '# derived-ok: <reason>' if it resolves under {DERIVED}",
                        )
                    )

        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                continue
            if node.value in (0, 1, -1, 2, 0.0, 1.0):
                continue
            if _is_index_context(node, parents) or _style_context(node, parents):
                continue
            if _tagged(lines, node.lineno, "literal-ok"):
                continue
            found.append(
                Finding(
                    path,
                    node.lineno,
                    "literal",
                    f"unclassified numeric literal {node.value!r}; read it from {DERIVED} or tag '# literal-ok: <reason>'",
                )
            )

    return sorted(found, key=lambda f: (f.line, f.kind))


def check_path(path):
    return check_source(path, Path(path).read_text())


def main(argv):
    args = argv or ["src", "experiments", "tools", "figures"]
    files = sorted({f for a in args for f in Path(a).rglob("*.py") if f.is_file()} | {Path(a) for a in args if a.endswith(".py")})
    findings = []
    checked = 0
    for f in files:
        if not f.is_file():
            continue
        source = f.read_text()
        if not is_plotting_module(ast.parse(source, filename=str(f))):
            continue
        checked += 1
        findings += check_source(f, source)
    for f in findings:
        print(f)
    if findings:
        print(f"\n{len(findings)} finding(s) in {checked} plotting module(s)")
        return 1
    print(f"ok: {checked} plotting module(s) clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
