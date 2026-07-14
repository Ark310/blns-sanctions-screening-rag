from ingest.parse import normalize_text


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
