import pytest

from app.core.plate.matcher import ApprovedIndex, plate_distance
from app.core.plate.policy import PlatePolicy, Reading, decide
from app.core.plate.rules import classify, normalise


def test_normalise_strips_spaces_dashes_and_case():
    assert normalise(" ab-c 1234 ") == "ABC1234" and normalise(None) == ""


@pytest.mark.parametrize("text,country,rule_prefix", [
    ("ABC 1234", "ZW", "ZW_CURRENT"), ("AED1733", "ZW", "ZW_CURRENT"), ("123-456A", "ZW", "ZW_LEGACY"),
    ("123 AB 81", "ZW", "ZW_MILITARY"), ("MH 12 AB 1234", "IN", "IN_STANDARD"), ("DL 1C AB 1234", "IN", "IN_STANDARD"),
    ("KA 01 1234", "IN", "IN_STANDARD"), ("22 BH 1234 AA", "IN", "IN_BH"), ("X 9", "UNKNOWN", None),
    ("AB 123 CD", "OTHER", None),
])
def test_country_classification(text, country, rule_prefix):
    c = classify(text)
    assert c.country == country
    assert (c.rule_id or "").startswith(rule_prefix or "")


def test_position_fixes_recover_ocr_confusions():
    c = classify("A8C 1234")        # 8 in a letter slot -> B
    assert c.text == "ABC1234" and c.country == "ZW" and c.cost == 1
    c = classify("MH12AB1Z34")      # Z in a digit slot -> 2
    assert c.text == "MH12AB1234" and c.country == "IN" and c.cost == 1


def test_invalid_indian_state_code_is_not_india():
    assert classify("XX12AB1234").country == "OTHER"


def test_too_many_fixes_is_not_forced_into_a_format():
    assert classify("8B81234", max_corrections=1).country != "ZW"


def test_distance_treats_lookalikes_as_cheap():
    assert plate_distance("ABC1234", "ABC1234") == 0
    assert plate_distance("ABO1234", "AB01234") == 0.3      # O and 0 look alike
    assert plate_distance("ABC1234", "ABD1234") == 1.0      # a real different letter
    assert plate_distance("ABC1234", "ABC123") == 1.0       # one character missing


INDEX = ApprovedIndex({1: "ABC1234", 2: "AED1733", 3: "MH12AB1234"})


def test_exact_confident_read_is_approved():
    d = decide(Reading("ABC 1234", 0.95), INDEX)
    assert (d.outcome, d.reason, d.country, d.matched_plate_id) == ("APPROVED", "EXACT_MATCH", "ZW", 1)


def test_exact_but_unsure_read_goes_to_review():
    assert decide(Reading("ABC1234", 0.6), INDEX).reason == "LOW_CONFIDENCE"


def test_corrected_read_never_goes_straight_to_approved():
    d = decide(Reading("A8C1234", 0.95), INDEX)
    assert (d.outcome, d.reason, d.normalised) == ("REVIEW", "MATCH_AFTER_CORRECTION", "ABC1234")
    d = decide(Reading("A8C1234", 0.95), INDEX, PlatePolicy(approve_after_correction=True))
    assert d.outcome == "APPROVED"


def test_one_character_off_goes_to_review_with_candidates():
    d = decide(Reading("ABD1234", 0.95), INDEX)
    assert (d.outcome, d.reason) == ("REVIEW", "NEAR_MATCH")
    assert d.candidates[0]["plate"] == "ABC1234" and d.matched_plate_id == 1


def test_valid_plate_not_on_list_is_not_approved():
    d = decide(Reading("ZZZ9999", 0.95), INDEX)
    assert (d.outcome, d.reason, d.country) == ("NOT_APPROVED", "NOT_IN_LIST", "ZW")


def test_indian_plate_on_list_and_off_list():
    assert decide(Reading("MH 12 AB 1234", 0.9), INDEX).outcome == "APPROVED"
    d = decide(Reading("DL 3C AB 5678", 0.9), INDEX)
    assert (d.outcome, d.country) == ("NOT_APPROVED", "IN")


def test_no_plate_and_unreadable():
    assert decide(None, INDEX).outcome == "NO_PLATE"
    assert decide(Reading("A?", 0.9), INDEX).outcome == "UNREADABLE"
    assert decide(Reading("ABC1234", 0.2), INDEX).outcome == "UNREADABLE"


def test_empty_list_never_approves():
    assert decide(Reading("ABC1234", 0.99), ApprovedIndex({})).outcome == "NOT_APPROVED"


def test_indian_district_zero_is_not_valid():
    # 'KL0IBB6697' must be KL 01 BB 6697, not district "0" + 3-letter series.
    c = classify("KLOIBB6697")
    assert (c.country, c.text) == ("IN", "KL01BB6697")


def test_stray_edge_character_is_trimmed_and_counted_as_a_correction():
    c = classify("OKL02BT6708")
    assert (c.country, c.text) == ("IN", "KL02BT6708")
    assert c.cost >= 1  # so the policy sends it to REVIEW, never auto-approve


def test_ind_hologram_text_is_removed_wherever_it_lands():
    from app.core.plate.reader import _clean
    assert _clean("KL22INDP1907") == "KL22P1907"
    assert _clean("INDKL01CR1247") == "KL01CR1247"
    assert _clean("MH12IND1234") == "MH12IND1234"   # 11 chars: a real 3-letter series
