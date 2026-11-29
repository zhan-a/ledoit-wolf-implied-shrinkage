#!/usr/bin/env python3
"""Fails on zero-width characters, non-breaking spaces, byte-order marks and soft hyphens: none is
visible in an editor or a diff, all survive copy-paste from a browser or a PDF, and a soft hyphen
inside an identifier breaks a search that looks correct on screen.

Typographic characters (em and en dashes, curly quotes, the ellipsis character) are reported but do
not fail. Exit 1 on any invisible character.
"""

import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".md", ".txt", ".cff", ".toml", ".yml", ".yaml", ".cfg", ".ini"}
SKIP_DIRS = {".git", ".venv", ".pytest_cache", "node_modules", "papers"}

# built from codepoints, so this file does not trip its own check
FAIL = {
    "\u200b": "zero-width space",
    "\u200c": "zero-width non-joiner",
    "\u200d": "zero-width joiner",
    "\u2060": "word joiner",
    "\ufeff": "BOM / zero-width no-break space",
    "\u00a0": "non-breaking space",
    "\u00ad": "soft hyphen",
}
REPORT = {
    "\u2014": "em dash",
    "\u2013": "en dash",
    "\u2026": "ellipsis",
    "\u2018": "left curly quote",
    "\u2019": "right curly quote",
    "\u201c": "left curly double quote",
    "\u201d": "right curly double quote",
}


def files():
    for p in sorted(ROOT.rglob("*")):
        if p.is_dir() or p.suffix not in SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        yield p


def scan(table):
    hits = []
    for p in files():
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for ch, label in table.items():
                col = line.find(ch)
                if col >= 0:
                    hits.append((p.relative_to(ROOT), lineno, col + 1, ch, label))
    return hits


def main():
    bad = scan(FAIL)
    for rel, lineno, col, ch, label in bad:
        name = unicodedata.name(ch, "?")
        print(f"  FAIL {rel}:{lineno}:{col}  {label} (U+{ord(ch):04X} {name})")
    soft = scan(REPORT)
    if soft:
        counts = {}
        for _, _, _, _, label in soft:
            counts[label] = counts.get(label, 0) + 1
        print("  note: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    if bad:
        print(f"\n{len(bad)} invisible character(s). These do not show in a diff.")
        return 1
    print(f"No invisible characters in {sum(1 for _ in files())} tracked text files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
