"""Loader tests, one per criterion in TARGETS.md T5, using the archived vintage.

Expected values are recorded in data/vintage/README.md and TARGETS.md section 7.

The archives are not in the repository (T5.1).
"""

import numpy as np
import pandas as pd
import pytest

from covest.data import french

# recorded in data/vintage/README.md
SPAN = ("1926-07", "2026-07")
MONTHS = 1201
IND_MISSING = 2868
BM_MISSING = 1453
IND_FIRST_FULL = "1969-07"
BM_FIRST_FULL = "1945-07"

needs_vintage = pytest.mark.skipif(not french.vintage_present(), reason=french.HOW_TO_OBTAIN)


def _no_download(key, into):
    raise AssertionError(f"download attempted: {key} into {into}")


@pytest.fixture(scope="module")
def industries():
    return french.load_49_industries()


@pytest.fixture(scope="module")
def size_bm():
    return french.load_100_size_bm()


@pytest.fixture(scope="module")
def rf():
    return french.load_rf()


@needs_vintage
def test_archives_match_their_recorded_hashes(monkeypatch):
    # T5.1
    monkeypatch.setattr(french, "download", _no_download)
    got = french.verify_archives()
    assert set(got) == set(french.ARCHIVES)
    for key, digest in got.items():
        assert digest == french.ARCHIVES[key][2]


@needs_vintage
def test_a_tampered_archive_is_rejected(tmp_path):
    original = french.ARCHIVES["factors"]
    fake = tmp_path / original[0]
    fake.write_bytes(french.archive_path("factors").read_bytes() + b"x")
    assert french.sha256(fake) != original[2]


def test_the_environment_directory_is_searched_first_and_nothing_is_downloaded(tmp_path, monkeypatch):
    # T5.1: COVEST_FRENCH_DIR, then data/vintage/, then the library
    monkeypatch.setenv(french.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(french, "VINTAGE", tmp_path / "vintage")
    monkeypatch.setattr(french, "download", _no_download)
    assert french.search_dirs() == [tmp_path, tmp_path / "vintage"]
    assert french.locate("factors") is None
    assert not french.vintage_present()
    name = french.ARCHIVES["factors"][0]
    (tmp_path / name).write_bytes(b"not an archive")
    assert french.locate("factors") == tmp_path / name
    assert french.url("factors") == french.LIBRARY + "F-F_Research_Data_Factors_CSV.zip"


def test_a_later_download_is_found_under_its_own_date(tmp_path, monkeypatch):
    monkeypatch.setenv(french.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(french, "VINTAGE", tmp_path / "vintage")
    later = tmp_path / "F-F_Research_Data_Factors_CSV_2026-10-26.zip"
    later.write_bytes(b"x")
    assert french.locate("factors") == later


def test_a_hash_mismatch_stops_unless_a_new_vintage_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv(french.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(french, "VINTAGE", tmp_path / "vintage")
    monkeypatch.setattr(french, "download", _no_download)
    monkeypatch.delenv(french.ENV_ACCEPT, raising=False)
    for key, (name, _, _) in french.ARCHIVES.items():
        (tmp_path / name).write_bytes(key.encode())
    with pytest.raises(ValueError, match=french.ENV_ACCEPT):
        french.verify_archives()
    monkeypatch.setenv(french.ENV_ACCEPT, "1")
    with pytest.warns(RuntimeWarning, match="sha256"):
        got = french.verify_archives()
    assert got == {key: french.sha256(tmp_path / name) for key, (name, _, _) in french.ARCHIVES.items()}
    assert all(got[key] != french.ARCHIVES[key][2] for key in got)


@needs_vintage
def test_block_is_the_value_weighted_monthly_one(industries, size_bm):
    # T5.2: the equal-weighted block shares the first three
    for frame, width in ((industries, 49), (size_bm, 100)):
        assert (str(frame.index[0]), str(frame.index[-1])) == SPAN
        assert len(frame) == MONTHS
        assert frame.shape[1] == width
    assert industries.loc["1926-07", "Agric"] == pytest.approx(0.0236, abs=1e-12)
    assert size_bm.loc["1926-07", "ME1 BM2"] == pytest.approx(0.123656, abs=1e-12)


@needs_vintage
def test_column_names_are_stripped(industries):
    # VW header pads names, EW does not
    assert "Hlth" in industries.columns
    assert not any(c != c.strip() for c in industries.columns)


@needs_vintage
def test_missing_codes_do_not_survive(industries, size_bm, rf):
    # T5.3: float compare, not string
    for frame in (industries, size_bm, rf.to_frame()):
        values = frame.to_numpy(dtype=float)
        for code in french.MISSING_CODES:
            assert not np.any(values == code / french.PERCENT)
            assert not np.any(values == code)
    assert industries.isna().to_numpy().sum() == IND_MISSING
    assert size_bm.isna().to_numpy().sum() == BM_MISSING
    assert rf.isna().sum() == 0


@needs_vintage
def test_the_sentinel_really_was_present_before_masking():
    # else the test above passes on an unmasked file
    lines = french._lines("industries")
    start = next(i for i, line in enumerate(lines) if line == french.VW_MONTHLY)
    header, rows = french._block(lines, start + 1)
    raw = np.array([[float(v) for v in r[1:]] for r in rows])
    assert int(np.sum(raw == -99.99)) == IND_MISSING


@needs_vintage
def test_units_are_decimal_not_percent(industries, rf):
    # T5.4: one archived row, raw text over 100
    assert industries.loc["1926-07", "Food"] == pytest.approx(0.09 / 100, abs=1e-15)
    assert rf.loc["1926-07"] == pytest.approx(0.22 / 100, abs=1e-15)
    assert rf.loc["2026-07"] == pytest.approx(0.33 / 100, abs=1e-15)


@needs_vintage
def test_first_fully_populated_month_is_measured_not_assumed(industries):
    # T5.5: 1969-07; Healthcare binds
    report = french.coverage(industries)
    assert report["first_full_month"] == IND_FIRST_FULL
    assert report["binding_column"] == "Hlth"
    assert report["missing_after_first_full"] == 0


@needs_vintage
def test_the_100_portfolio_universe_has_no_clean_start(size_bm):
    # T5.6: complete at 1945-07, then missingness recurs
    report = french.coverage(size_bm)
    assert report["first_full_month"] == BM_FIRST_FULL
    assert report["missing_after_first_full"] > 0


@needs_vintage
def test_returns_and_the_risk_free_rate_share_one_index(industries, size_bm, rf):
    # T5.7
    assert industries.index.equals(rf.index)
    assert size_bm.index.equals(rf.index)
    assert isinstance(rf.index, pd.PeriodIndex)
    assert rf.index.freqstr == "M"


@needs_vintage
def test_the_index_is_contiguous_monthly(industries):
    expected = pd.period_range(industries.index[0], industries.index[-1], freq="M")
    assert industries.index.equals(expected)


@needs_vintage
def test_the_market_series_loads_and_shares_the_risk_free_index(rf):
    # 9.9's only regime input, from the archived factors file
    mkt = french.load_market_excess()
    assert mkt.index.equals(rf.index)
    assert mkt.loc["1926-07"] == pytest.approx(2.89 / 100, abs=1e-15)
    assert mkt.isna().sum() == 0


@needs_vintage
def test_the_factors_block_carries_all_four_columns(rf):
    # load_rf and load_market_excess are two views of one block
    factors = french.load_factors()
    assert list(factors.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    pd.testing.assert_series_equal(factors["RF"], rf)
    assert len(factors) == MONTHS


@needs_vintage
def test_a_naive_read_would_have_failed():
    # the preamble fixes pandas' field count
    import io

    with pytest.raises(pd.errors.ParserError):
        text = "\n".join(french._lines("industries"))
        pd.read_csv(io.StringIO(text))


@needs_vintage
def test_verify_archives_raises_on_a_tampered_vintage(monkeypatch):
    monkeypatch.delenv(french.ENV_ACCEPT, raising=False)
    original = french.ARCHIVES["factors"]
    tampered = (original[0], original[1], "0" * 64)
    monkeypatch.setitem(french.ARCHIVES, "factors", tampered)
    with pytest.raises(ValueError, match="sha256"):
        french.verify_archives()
