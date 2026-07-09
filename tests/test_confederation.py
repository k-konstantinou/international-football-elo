"""
Tests for the country -> confederation lookup, including a coverage check
against the actual dataset so a large "OTHER" bucket (a sign of missing
mappings) fails loudly.
"""

from predictor_cs.confederation import get_confederation, ALL_CONFEDERATIONS, OTHER
from predictor_cs.data_loading import load_clean_matches


def test_known_countries():
    assert get_confederation("Brazil") == "CONMEBOL"
    assert get_confederation("Germany") == "UEFA"
    assert get_confederation("Japan") == "AFC"
    assert get_confederation("Nigeria") == "CAF"
    assert get_confederation("United States") == "CONCACAF"
    assert get_confederation("New Zealand") == "OFC"


def test_current_confederation_affiliations():
    """A few countries whose current confederation doesn't match a naive
    geographic guess (or that have moved confederations historically) --
    pinned explicitly since test_known_countries only spot-checks
    unambiguous cases."""
    assert get_confederation("Australia") == "AFC"  # moved from OFC in 2006
    assert get_confederation("Israel") == "UEFA"  # UEFA member since 1994
    assert get_confederation("Guyana") == "CONCACAF"  # not CONMEBOL
    assert get_confederation("Suriname") == "CONCACAF"  # not CONMEBOL
    assert get_confederation("British Guiana") == "CONCACAF"  # pre-1967 Guyana
    assert get_confederation("Dutch Guyana") == "CONCACAF"  # alias for Guyana


def test_unknown_country_is_other():
    assert get_confederation("Wakanda") == OTHER


def test_all_returns_are_valid_confederations():
    for country in ["Brazil", "Germany", "Japan", "Nigeria", "Wakanda"]:
        assert get_confederation(country) in ALL_CONFEDERATIONS


def test_dataset_coverage_is_high():
    """Almost every host country in the real data should map to a real
    confederation -- guards against a mapping regression silently dumping
    lots of matches into OTHER."""
    played, _future = load_clean_matches()
    confeds = played["country"].apply(get_confederation)
    other_fraction = (confeds == OTHER).mean()
    assert other_fraction < 0.02, f"OTHER fraction too high: {other_fraction:.3%}"
