from ingest.parse import normalize_text, parse_search_fields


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
