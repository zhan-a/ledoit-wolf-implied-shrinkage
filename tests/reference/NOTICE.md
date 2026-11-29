# tests/reference/

An independent reference implementation, vendored so that `lw_const_corr` is checked against
the authors' own code (TARGETS.md T9.1).

## covCor.py

- **Source:** https://github.com/pald22/covShrinkage, linked as the official Python code from
  Michael Wolf's publications page at the University of Zurich.
- **Retrieved:** 2026-09-24.
- **SHA-256 as retrieved:** `599b2b6bfe33fc1958eb2344003a5166c30966fb2724029c120e7d4c2453dc21`
- **Modifications, two:** (1) the trailing demo block was removed: ten lines, six of them code,
  that read a CSV from a hard-coded Windows path and called the function at import time, so that
  importing the unmodified file raises. (2) Line endings were normalised from CRLF to LF. Nothing
  inside `covCor` was touched: stripping the carriage returns from the upstream file and keeping
  its first 117 lines reproduces the vendored file exactly. The hash above is of the file before
  both changes; the vendored file's SHA-256 is
  `9768cdf8129014351d45b26290df27666d79e83be2311482ce3ffb4cfd74a336`.

## Licence provenance

The **file** carries a BSD 2-clause header: "Copyright (c) 2014-2021, Olivier Ledoit and
Michael Wolf". The **repository** ships an MIT `LICENSE` naming a different holder,
"Copyright (c) 2022 Anonymous Panda", reproduced here as `LICENSE`.

Both are permissive and permit redistribution with their notices retained, so both are kept here
verbatim. The discrepancy is recorded and left unresolved.
