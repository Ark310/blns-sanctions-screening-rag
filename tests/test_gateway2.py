"""Gateway 2 (app/gateway2.py): payload similarity is the base, customer-field penalties come
off it, an entity-type mismatch rejects the case, send_to_ai at adjusted >= 80."""
import hashlib

import pytest

from app import wl_db
from app.gateway2 import (Gateway2Config, chunk_payload, compare_country, compare_dob, compare_entity_type,
                          compare_name, find_candidates, normalize_country, normalize_dob, score_candidate)

CFG = Gateway2Config()
SEP = "-" * 50
PAYLOAD = ("Entity Name: ASIA SUN TRADING CO. LTD. Reference No.:41536 Reason: BURMA-EO14014 "
           "Address Information " + SEP + " Address Type: Unknown City: Bahan Country: Burma "
           "AKA Listing " + SEP + " Full: ASIA SUN TRADING First: Last: " + SEP)
OTHER = "Name: Jon Ewyler, Reference No.:12345 Address Information City: Pico Country: Panama"


def fake_embed(texts):
    """Bag of words hashed into 64 dims: identical text -> 100, unrelated text -> low."""
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        out.append(v)
    return out


def prev(**kw):
    return dict(WL_ID=1, Source_ID="s1", Entity_Name="Asia Trading", Entity_DOB=None,
                Entity_Country="Canada", Entity_Type="Organization") | kw


ALERT = dict(ClientID="c1", Entity_Name="Asia Trading", Entity_DOB=None, Entity_Country="CA", Entity_Type="Company",
             Matched_Payload=PAYLOAD)

# How a whitelisted record's customer is screened: the field layout sets its entity type.
LAYOUTS = {"bank": ("Beneficiary Bank Name,Beneficiary Bank Country", "Asia Trading,Canada"),     # Organization
           "person": ("First Name,Last Name,Country", "Asia,Trading,Canada"),                        # Individual
           "plain": ("Name,Country", "Asia Trading,Canada")}                                        # type unknown


def add(con, uid, payload=PAYLOAD, client="c1", layout="bank"):
    fields, values = LAYOUTS[layout]
    wl_db.upsert(con, dict(ClientID=client, Unique_ID=uid, Screened_Fields=fields, Screened_Values=values,
                           Database_Screened="TEST.BDF", Screened_Date="1/1/2026", Matched_Details=payload,
                           Analyst_Allow_Reasoning="test"))


# --- the example from the spec: 92, DOB different -> 67
def test_spec_example_dob_penalty():
    c = score_candidate(ALERT | {"Entity_DOB": "1970-01-01"}, prev(Entity_DOB="1980-05-05"), 92.0, CFG)
    assert (c["adjusted_similarity"], c["dob"]["material_difference"], c["send_to_ai"]) == (67.0, True, False)


def test_matches_add_nothing_and_missing_fields_cost_nothing():
    c = score_candidate(ALERT, prev(Entity_Country=None, Entity_Type=None), 85.0, CFG)
    assert c["adjusted_similarity"] == 85.0 and c["send_to_ai"]


def test_all_penalties_and_floor_at_zero():
    c = score_candidate(ALERT | {"Entity_Name": "Mary Smith", "Entity_DOB": "1970", "Entity_Country": "Peru"},
                        prev(Entity_DOB="1971"), 40.0, CFG)
    assert (c["name"]["penalty"], c["dob"]["penalty"], c["country"]["penalty"]) == (-15, -25, -10)
    assert c["adjusted_similarity"] == 0.0


def test_entity_type_mismatch_rejects_regardless_of_similarity():
    c = score_candidate(ALERT | {"Entity_Type": "Person"}, prev(), 100.0, CFG)
    assert c["candidate_rejected"] and c["rejection_reason"] == "ENTITY_TYPE_MISMATCH"
    assert not c["send_to_ai"]


def test_threshold_is_configurable():
    assert not score_candidate(ALERT, prev(), 85.0, Gateway2Config(ai_threshold=90))["send_to_ai"]


# --- field normalisation
@pytest.mark.parametrize("a,b", [("Canada", "CA"), ("CAN", "canada"), ("Burma", "Myanmar"), ("UK", "United Kingdom")])
def test_country_variants_equal(a, b):
    assert normalize_country(a) == normalize_country(b)
    assert compare_country(a, b, CFG)["penalty"] == 0


@pytest.mark.parametrize("a,b", [("Person", "Individual"), ("Company", "Organization"), ("Business", "Entity")])
def test_entity_type_variants_equal(a, b):
    assert not compare_entity_type(a, b)["different"]


def test_dob_only_compares_parts_both_sides_give():
    assert normalize_dob("1958-00-00") == (1958, None, None)
    assert normalize_dob("12 Mar 1985") == normalize_dob("1985-03-12") == (1985, 3, 12)
    assert normalize_dob("03/04/1985") == (1985, None, None)          # day/month order unknown
    assert not compare_dob("1970", "1970-03-12", CFG)["material_difference"]
    assert compare_dob("1985-03-12", "1985-03-13", CFG)["material_difference"]
    assert compare_dob("not known", "1985", CFG)["compared"] is False


def test_name_order_ignored_and_threshold_configurable():
    assert compare_name("Jon Ewyler", "EWYLER, JON", CFG)["similarity"] == 100.0
    near = compare_name("Jon Ewyler", "John Ewler", CFG)
    assert not near["materially_different"] and near["similarity"] < 100
    assert compare_name("Jon Ewyler", "John Ewler", Gateway2Config(name_threshold=99))["penalty"] == -15


# --- chunking
def test_listing_chunked_by_section_and_block():
    assert chunk_payload(PAYLOAD) == [
        "Entity Name: ASIA SUN TRADING CO. LTD. Reference No.:41536 Reason: BURMA-EO14014",
        "Address Type: Unknown City: Bahan Country: Burma", "Full: ASIA SUN TRADING First: Last:"]


def test_long_block_split_under_max_chars():
    text = " ".join(f"Sentence number {i} about something." for i in range(100))
    chunks = chunk_payload(text, max_chars=200)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)


# --- end to end against a whitelist.db
def test_find_candidates_ranks_and_caches(tmp_path):
    con = wl_db.connect(tmp_path / "w.db")
    with con:
        add(con, "same")
        add(con, "other", payload=OTHER, layout="plain")
        add(con, "person", layout="person")
    calls = []

    def embed(texts):
        calls.append(len(texts))
        return fake_embed(texts)

    r = find_candidates(ALERT, con, embed=embed)
    assert r["send_to_ai"] and [c["Source_ID"] for c in r["candidates"]] == ["same"]
    assert r["candidates"][0]["payload_similarity"] == 100.0
    rejected = next(c for c in r["near_misses"] if c["Source_ID"] == "person")
    assert rejected["rejection_reason"] == "ENTITY_TYPE_MISMATCH"
    first = len(calls)
    find_candidates(ALERT, con, embed=embed)
    assert len(calls) == first + 1                                  # previous payloads came from the cache


def test_other_clients_entries_never_compared_or_embedded(tmp_path):
    con = wl_db.connect(tmp_path / "w.db")
    with con:
        add(con, "other-client", client="c2")
        add(con, "same-client", client=" C1 ")
    embedded = []

    def embed(texts):
        embedded.extend(texts)
        return fake_embed(texts)

    r = find_candidates(ALERT, con, embed=embed)
    assert r["compared"] == 1 and [c["Source_ID"] for c in r["candidates"]] == ["same-client"]
    assert len(embedded) == 2 * len(chunk_payload(PAYLOAD))       # the alert + the c1 entry only
    assert find_candidates(ALERT | {"ClientID": "c3"}, con, embed=embed)["compared"] == 0


def test_no_client_id_compares_nothing(tmp_path):
    con = wl_db.connect(tmp_path / "w.db")
    with con:
        add(con, "1")
    assert find_candidates(ALERT | {"ClientID": None}, con, embed=fake_embed)["compared"] == 0


def test_matrix_scores_equal_row_by_row(tmp_path):
    from app.gateway2 import _unit, client_index, embed_missing, payload_similarities, payload_similarity
    con = wl_db.connect(tmp_path / "w.db")
    with con:
        for i, payload in enumerate((PAYLOAD, OTHER, OTHER + " Notes: extra text here", PAYLOAD.replace("Bahan", "Yangon"))):
            add(con, str(i), payload=payload)
    embed_missing(con, fake_embed, CFG, "c1")
    index = client_index(con, CFG, "c1")
    current = _unit(fake_embed(chunk_payload(PAYLOAD)))
    fast = payload_similarities(current, index)
    for wl_id, got in zip(index.wl_ids, fast):
        payload = con.execute("SELECT Matched_Details FROM WL_Records WHERE rowid = ?", (int(wl_id),)).fetchone()[0]
        assert got == pytest.approx(payload_similarity(current, _unit(fake_embed(chunk_payload(payload)))), abs=0.01)
