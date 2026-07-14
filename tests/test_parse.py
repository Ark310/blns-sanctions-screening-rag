from ingest.parse import normalize_text, parse_search_fields, parse_listing, build_case_text


def test_normalize_none_and_blank():
    assert normalize_text(None) == ""
    assert normalize_text("   ") == ""


def test_normalize_collapses_whitespace():
    assert normalize_text("Entity   Name:    Foo   Bar") == "Entity Name: Foo Bar"


def test_normalize_repairs_mojibake():
    # classic UTF-8-read-as-cp1252 artifact for "Vehículos"
    assert normalize_text("VehÃ­culos") == "Vehículos"


def test_normalize_keeps_clean_unicode():
    assert normalize_text("Baden-Württemberg") == "Baden-Württemberg"


def test_parse_search_fields_aligned():
    fields = "Beneficiary Name,Beneficiary Country,Beneficiary City"
    values = "ACME CORP,COSTA RICA,SAN JOSE"
    out = parse_search_fields(fields, values)
    assert out["Beneficiary Name"] == "ACME CORP"
    assert out["Beneficiary Country"] == "COSTA RICA"
    assert out["Beneficiary City"] == "SAN JOSE"
    assert out["raw"] == "ACME CORP, COSTA RICA, SAN JOSE"


def test_parse_search_fields_misaligned_keeps_raw_only():
    # address value contains an extra comma -> counts differ -> only raw
    fields = "Name,Street Address,City"
    values = "ACME CORP,123 MAIN ST, SUITE 4,TORONTO"
    out = parse_search_fields(fields, values)
    assert out == {"raw": "ACME CORP, 123 MAIN ST, SUITE 4, TORONTO"}


def test_parse_search_fields_empty():
    assert parse_search_fields(None, None) == {"raw": ""}


SAMPLE_LISTING = (
    "Entity   Name: Transportes del Sol, S.A.   Reference No.:4200101   "
    "Reason:    Notes:According to a news report the company was raided for tax "
    "evasion.   Address Information    Country: Costa Rica   AKA Listing    "
    "AKA    Full: Transol    Additional Information    Position: Under "
    "investigation for tax evasion.  "
)


def test_parse_listing_fields():
    out = parse_listing(SAMPLE_LISTING)
    assert out["listed_name"] == "Transportes del Sol, S.A."
    assert out["reference_no"] == "4200101"
    assert "tax evasion" in out["notes"].lower()
    assert "Costa Rica" in out["countries"]
    assert "Transol" in out["akas"]
    assert "investigation" in out["position"].lower()


def test_parse_listing_empty():
    out = parse_listing(None)
    assert out["raw"] == ""
    assert out["countries"] == []
    assert out["akas"] == []


def test_build_case_text_contains_key_signals():
    search = {"raw": "ACME CORP, COSTA RICA"}
    listing = parse_listing(SAMPLE_LISTING)
    text = build_case_text(search, ["Transportes del Sol, S.A."], listing)
    assert "ACME CORP" in text
    assert "Transportes del Sol" in text
    assert "tax evasion" in text.lower()
