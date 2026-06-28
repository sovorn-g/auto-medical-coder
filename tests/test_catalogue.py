"""Phase 0 acceptance: catalogue loads, codes are dotted, count > 60,000 (execute-plan §10)."""

from __future__ import annotations

import re

from auto_medical_coder.catalogue import dot_code, load_catalogue

_DOTTED = re.compile(r"^[A-Z0-9]{3}(\.[A-Z0-9]{1,4})?$")


def test_dot_code_reinserts_decimal():
    assert dot_code("E119") == "E11.9"
    assert dot_code("I10") == "I10"  # 3-char category unchanged
    assert dot_code("F33") == "F33"


def test_catalogue_loads():
    df = load_catalogue()
    assert len(df) > 60_000, f"expected >60k codes, got {len(df)}"
    assert set(df.columns) >= {"code", "description"}


def test_codes_are_dotted_and_well_formed():
    df = load_catalogue()
    bad = df[~df["code"].str.match(_DOTTED)]
    assert bad.empty, f"non-dotted/malformed codes: {bad['code'].head().tolist()}"


def test_descriptions_nonempty():
    df = load_catalogue()
    assert df["description"].notna().all()
    assert (df["description"].str.len() > 0).all()


def test_codes_unique():
    df = load_catalogue()
    assert df["code"].is_unique


def test_known_codes_present():
    df = load_catalogue().set_index("code")
    for c in ["E11.9", "I10", "J44.9", "N18.6"]:
        assert c in df.index, f"{c} missing from catalogue"
