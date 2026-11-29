# data/vintage/

The three Kenneth French Data Library files behind every stored number, downloaded on
**2026-09-24**. French revises history in place as CRSP revisions propagate, so every analysis
cites this vintage. Each file states its source vintage on line 1: "This file was created using the
202607 CRSP database." The 2026-09-24 in each filename is the download date.

**The files are not in this repository.** French publishes no terms permitting redistribution.
The table verifies a copy as this vintage, byte for byte:

| File | Bytes | SHA-256 |
|---|---|---|
| `49_Industry_Portfolios_CSV_2026-09-24.zip` | 489,046 | `b197eab1059757f3cfa2b92fd520197372237104d3d46a3000c8061e5066a302` |
| `100_Portfolios_10x10_CSV_2026-09-24.zip` | 2,072,323 | `28f1530cc4073b62c4818de1a1c1f1d8d870947929777514c93e9176e6daea0e` |
| `F-F_Research_Data_Factors_CSV_2026-09-24.zip` | 13,067 | `b840dba55d319f4818fc7300e65c52eff5f64870c8d495fa58ff5d4cd749f5eb` |

- `49_Industry_Portfolios_CSV_2026-09-24.zip`, containing `49_Industry_Portfolios.csv`, from
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip
- `100_Portfolios_10x10_CSV_2026-09-24.zip`, containing `100_Portfolios_10x10.csv`, from
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/100_Portfolios_10x10_CSV.zip
- `F-F_Research_Data_Factors_CSV_2026-09-24.zip`, containing `F-F_Research_Data_Factors.csv`, from
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip

## Obtaining the files

The loader (`src/covest/data/french.py`) reads the first copy of each file it finds in:

1. the directory named by the environment variable `COVEST_FRENCH_DIR`;
2. this directory, `data/vintage/`;
3. French's library, downloading the file from the URL above into the first of the two directories
   that applies.

Whatever it finds is hashed against the table before it is read. A different hash means French has
revised the file since 2026-09-24: the run stops with a message naming both hashes, unless
`COVEST_ACCEPT_NEW_VINTAGE=1`, in which case the loader warns and reads the file, and the
experiment scripts record the observed hashes under `vintage_sha256` in their sidecars. A
downloaded file whose hash matches is saved under the recorded name; one that differs is saved
under its own download date (`49_Industry_Portfolios_CSV_2026-10-26.zip`, say), and the loader uses
the newest such file when the recorded one is absent. Tests that need the files skip, with this
explanation, when no copy is present; the search order and the hash guard are tested on fakes.

Nothing in this directory is tracked except this README and the measurement below.

## A later download, measured

`tools/compare_vintages.py` compares two copies of the archives cell by cell and, given two
`data/derived/` directories, the stored tables row by row. Its comparison against the files
French served on 2026-10-26 is recorded in [download-2026-10-26.json](download-2026-10-26.json):

- The served files were created using the 202608 CRSP database and run to 2026-08; none of the
  three hashes matched.
- Over the 1,201 common months, 113 of the 58,849 cells of the 49-industry block changed, 89 of the
  120,100 cells of the 100-portfolio block and 2 of the 4,804 cells of the factor block, by at most
  0.0702, 0.0234 and 0.0004 in decimal return; no missing cell appeared or disappeared.
- Rerun on that download with the new vintage accepted, the pipeline appends one rebalance
  (2026-08) and moves the stored tables by at most 0.0044 in any monthly portfolio return
  (`backtest_per_date.csv`), 0.0078 in the annualised Sharpe ratio of any strategy
  (`backtest_metrics.csv`; 0.0091 within a regime subset, `backtest_regime_metrics.csv`), 2.12 in
  any condition number, 8.2e-5 in any per-rebalance extension coefficient
  (`extension_per_date.csv`) and 0.00062 in any extension summary statistic
  (`extension_summary.csv`). The regime labels of the common months are unchanged. Key `derived`
  in the JSON has every table and column.

## Measured facts of this vintage

| | 49 Industry | 100 Size/B-M |
|---|---|---|
| Monthly value-weighted block spans | 192607 to 202607 | 192607 to 202607 |
| Columns | 49 | 100 |
| Blocks in file | 8 | 10 |
| Missing code as spelled | `-99.99` | `-99.9900` |
| Missing cells in that block | 2,868 | 1,453 |
| First month with every column populated | **196907** | 194507 |

The Fama/French 3 Factors monthly block spans 192607 to 202607, carries columns `Mkt-RF`, `SMB`,
`HML`, `RF`, contains no missing codes, and is in percent per month.

## Traps these files set

Each was verified against the archived bytes and produces silently wrong numbers if missed:

1. **The 49-industry usable start is 196907, not 196307.** Healthcare (`Hlth `) is missing
   continuously from 192607 through 196906; from 196907 to 202607 that block has zero missing
   cells (TARGETS.md T5.5).
2. **The missing code is spelled differently in the two files** (table above). Filtering on the
   string `-99.99` misses all 1,453 missing cells of the 100-portfolio file; the comparison is by
   float value.
3. **`-999` never occurs** in this vintage, although both preambles mention it.
4. **`-100.0` occurs as genuine data** (2 cells, a total loss), so the sentinel test is not
   widened to "anything near -100".
5. **Column names in the 49-industry value-weighted header are space-padded** (`Food `, `Hlth `)
   while the equal-weighted header in the same file is not. Every name is stripped.
6. **Only the full line `  Average Value Weighted Returns -- Monthly` is unique.** The substring
   `Average Value Weighted Returns` also matches the annual block, and `-- Monthly` also matches
   the equal-weighted block.
7. **The factors file's monthly block has no title line**, and its two column headers are
   byte-identical, so the loader takes the first block under the `,Mkt-RF,SMB,HML,RF` header and
   checks that every date in it is a 6-digit YYYYMM.
8. **Every line ends CRLF**, blank lines separate blocks, and every file ends with a copyright
   footer. A naive `read_csv` raises a ParserError on all three.
