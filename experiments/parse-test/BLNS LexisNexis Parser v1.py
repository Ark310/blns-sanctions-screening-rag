# -*- coding: utf-8 -*-
"""
BLNS LexisNexis listing parser
==============================

Turns raw LexisNexis listing text (one listing per row) into clean, service-ready
rows for the BLNS /adjudicate/fast engine.

Usage
-----
  Double-click "Run BLNS Parser.bat"  -> pick the input Excel, then where to save.
  or:  python blns_ln_parser.py  INPUT.xlsx  [OUTPUT.xlsx]

Input
-----
  An .xlsx whose listing text sits in one column (column A by default; if column A
  does not contain listings, the column that does is detected automatically).
  A header row is detected and skipped.

Output
------
  Column A  ID       -- source row number + letter: 1a, 1b, 1c ... (aa, ab after z)
  Column B  Parsed   -- one labelled record in the format the engine reads, e.g.
      Listed Name: Maya Sharma  Entity Type (inferred): individual  Reference No.: 13210033
      State: Lumbini Province  Country: Nepal  DOB: 1964-01-20  ...

  "1a" is the main record. Every further letter is a variant: one row per
  name (main name, each alias, and a romanised copy of each non-Latin name)
  x each distinct DOB x each distinct address block.

Rules
-----
  * Entity type is never stated in these listings, so it is INFERRED and written as
    "Entity Type (inferred): ..." -- the engine only treats "Entity Type:" as a
    declared type, so a guess is never mistaken for a declared one.
      country       the name is a country AND the listing is jurisdiction-level
                    (FATF / AML-CFT reason, or no reference number and no personal
                    details). "Hong Kong" is also a person's name, and stays individual.
      organization  name carries a company word, or the listing has "Company Name:"
      individual    otherwise
  * "None", "Unknown" and empty values are dropped; an empty "Reference No." never
    swallows the next label.
  * Text is normalised the way the engine reads it: Unicode NFKC (e.g. the Korean
    compatibility hanja U+F9E1 -> U+674E), curly quotes straightened, invisible
    zero-width characters removed.
  * Identical address blocks and identical DOBs are merged before expansion.
  * Year-only DOBs are kept exactly as LexisNexis writes them (YYYY-00-00).
  * Non-Latin names keep their original row and gain a romanised row, tagged with
    the script and the method:
      Devanagari, Bengali and other Indic scripts -- rule-based, restores the implied
          vowel and applies Hindi schwa deletion (माया शर्मा -> Maya Sharma)
      Hangul -- by syllable, surname in its conventional spelling (이정은 -> Lee Jeong Eun)
      Japanese kana -- romaji (いのうえ かずひろ -> Inoue Kazuhiro)
      Chinese characters -- pinyin, EXCEPT in Japanese or Korean listings, where they
          are kanji / hanja and a Mandarin reading would be wrong; those are tagged and
          left to the listing's kana / Hangul alias
      Arabic, Khmer and others -- anyascii, tagged "low confidence"
      Chinese telegraph codes ("1313 1347") -- tagged, never treated as a name
"""
import os
import re
import string
import sys
import unicodedata
from collections import OrderedDict

try:
    import openpyxl
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError:                                           # pragma: no cover
    sys.exit("This script needs openpyxl:  python -m pip install openpyxl")

try:
    from anyascii import anyascii as _anyascii
except ImportError:                                           # pragma: no cover
    _anyascii = None

# ---------------------------------------------------------------- settings --
# Short, risk-bearing text the engine's LLM stage uses when assessing the listing.
# "Notes" is left out: it can run to tens of thousands of characters.
INCLUDE_REASON = True
INCLUDE_POSITION = True

EMPTY = {"", "none", "unknown", "n/a", "na", "null", "-"}

# Labels LexisNexis uses inside each block. Longest first so "Street 1" wins over
# "Street", "Postal Code" is never read as "Code", etc.
ADDRESS_LABELS = ["Address Type", "Street 1", "Street 2", "Street 3", "Street",
                  "Postal Code", "City", "State", "Province", "Country"]
AKA_LABELS = ["Full", "First", "Middle", "Last", "Type", "Category"]
EXTRA_LABELS = ["DOB", "Citizenship", "Nationality", "PlaceOfBirth", "Place of Birth",
                "Position", "Company Name", "Gender", "Title", "Identification",
                "ID Number", "Passport"]

COMPANY_WORDS = {
    "inc", "ltd", "llc", "sa", "gmbh", "corp", "corporation", "limited", "company", "co",
    "plc", "group", "holdings", "trading", "enterprises", "nv", "spa", "ag", "bv", "sarl",
    "pty", "incorporated", "llp", "lp", "bank", "banking", "bancorp", "trust", "capital",
    "financial", "finance", "savings", "insurance", "assurance", "securities", "asset",
    "assets", "investment", "investments", "partners", "ventures", "fund", "funds",
    "aktiengesellschaft", "gesellschaft", "aktiebolag", "kabushiki", "airline", "airlines",
    "airways", "shipping", "logistics", "energy", "petroleum", "oil", "gas", "mining",
    "steel", "pharma", "pharmaceutical", "technologies", "technology", "systems",
    "solutions", "industries", "manufacturing", "motors", "telecom", "sas", "srl", "ab",
    "oy", "as", "kk", "pte", "bhd", "sdn", "foundation", "association", "institute",
    "university", "ministry", "department", "agency", "authority", "council", "committee",
    "party", "church", "studios", "touring", "services", "international", "consulting",
}

COUNTRIES = {
    "afghanistan", "albania", "algeria", "andorra", "angola", "antigua and barbuda",
    "argentina", "armenia", "australia", "austria", "azerbaijan", "bahamas", "bahrain",
    "bangladesh", "barbados", "belarus", "belgium", "belize", "benin", "bhutan", "bolivia",
    "bosnia and herzegovina", "botswana", "brazil", "brunei", "bulgaria", "burkina faso",
    "burundi", "cabo verde", "cambodia", "cameroon", "canada", "central african republic",
    "chad", "chile", "china", "colombia", "comoros", "congo", "costa rica", "cote d'ivoire",
    "croatia", "cuba", "cyprus", "czech republic", "czechia",
    "democratic republic of the congo", "denmark", "djibouti", "dominica",
    "dominican republic", "ecuador", "egypt", "el salvador", "equatorial guinea",
    "eritrea", "estonia", "eswatini", "ethiopia", "fiji", "finland", "france", "gabon",
    "gambia", "georgia", "germany", "ghana", "gibraltar", "greece", "grenada", "guatemala",
    "guinea", "guinea-bissau", "guyana", "haiti", "honduras", "hong kong", "hungary",
    "iceland", "india", "indonesia", "iran", "iraq", "ireland", "israel", "italy",
    "jamaica", "japan", "jordan", "kazakhstan", "kenya", "kiribati", "kosovo", "kuwait",
    "kyrgyzstan", "laos", "latvia", "lebanon", "lesotho", "liberia", "libya",
    "liechtenstein", "lithuania", "luxembourg", "macau", "macao", "madagascar", "malawi",
    "malaysia", "maldives", "mali", "malta", "marshall islands", "mauritania", "mauritius",
    "mexico", "micronesia", "moldova", "monaco", "mongolia", "montenegro", "morocco",
    "mozambique", "myanmar", "burma", "namibia", "nauru", "nepal", "netherlands",
    "new zealand", "nicaragua", "niger", "nigeria", "north korea", "north macedonia",
    "norway", "oman", "pakistan", "palau", "palestine", "panama", "papua new guinea",
    "paraguay", "peru", "philippines", "poland", "portugal", "qatar", "romania", "russia",
    "russian federation", "rwanda", "saint kitts and nevis", "saint lucia",
    "saint vincent and the grenadines", "samoa", "san marino", "sao tome and principe",
    "saudi arabia", "senegal", "serbia", "seychelles", "sierra leone", "singapore",
    "slovakia", "slovenia", "solomon islands", "somalia", "south africa", "south korea",
    "korea republic of", "republic of korea", "south sudan", "spain", "sri lanka", "sudan",
    "suriname", "sweden", "switzerland", "syria", "taiwan", "tajikistan", "tanzania",
    "thailand", "timor-leste", "togo", "tonga", "trinidad and tobago", "tunisia",
    "turkey", "turkiye", "turkmenistan", "tuvalu", "uganda", "ukraine",
    "united arab emirates", "united kingdom", "united states", "uruguay", "uzbekistan",
    "vanuatu", "vatican", "venezuela", "vietnam", "viet nam", "yemen", "zambia",
    "zimbabwe", "cayman islands", "british virgin islands", "bermuda", "isle of man",
    "jersey", "guernsey", "curacao", "aruba", "puerto rico", "greenland", "kurdistan",
}


# ------------------------------------------------------------------ helpers --
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'",
                         "“": '"', "”": '"', "„": '"', "′": "'"})


def clean(value):
    """Trim a value; drop LexisNexis placeholders. NFKC folds compatibility code
    points to their canonical form -- e.g. Korean-sourced data stores the hanja for
    'Lee' as U+F9E1, which looks identical to U+674E but compares as different."""
    v = unicodedata.normalize("NFKC", value or "")
    # Invisible format characters (zero-width space, BOM, direction marks) break
    # matching and survive NFKC. The two joiners (U+200C/U+200D) are kept only inside
    # Indic text, where they change how a word is written.
    indic = bool(re.search("[ऀ-෿]", v))
    v = "".join(ch for ch in v
                if unicodedata.category(ch) != "Cf" or (indic and ch in "‌‍"))
    v = v.translate(_QUOTES)                         # ‘Imad -> 'Imad, as the engine reads it
    v = re.sub(r"-{3,}", " ", v)
    v = re.sub(r"\s+", " ", v).strip().strip(",;").strip()
    return "" if v.lower() in EMPTY else v


def split_blocks(section):
    """Blocks inside a section are separated by runs of dashes."""
    return [b for b in re.split(r"-{10,}", section or "") if b.strip()]


def section(text, start, ends):
    """Text between a section heading and the next heading."""
    i = text.find(start)
    if i < 0:
        return ""
    i += len(start)
    j = min([text.find(e, i) for e in ends if text.find(e, i) >= 0] or [len(text)])
    return text[i:j]


def labelled(block, labels):
    """Read 'Label: value' pairs from a block. A value runs until the next known
    label or the end of the block, so values containing colons or single spaces
    are kept whole."""
    alt = "|".join(re.escape(l) for l in sorted(labels, key=len, reverse=True))
    rx = re.compile(rf"(?<![A-Za-z])({alt})\s*:\s*(.*?)(?=(?<![A-Za-z])(?:{alt})\s*:|$)", re.S)
    out = OrderedDict()
    for label, value in rx.findall(block):
        out.setdefault(label, []).append(clean(value))
    return out


def first(d, *keys):
    for k in keys:
        for v in d.get(k, []):
            if v:
                return v
    return ""


def dedupe(seq):
    seen, out = set(), []
    for x in seq:
        key = x.lower() if isinstance(x, str) else tuple(sorted(x.items()))
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


# ---------------------------------------------------------- script handling --
def script_of(text):
    """Dominant writing system of a name, from Unicode character names.
    Groups of 4 digits ('1313 1347') are Chinese telegraph codes, not a name."""
    if re.fullmatch(r"\s*\d{4}(\s+\d{4})*\s*", text or ""):
        return "chinese telegraph code"
    counts = {}
    for ch in text:
        if ch.isalpha():
            s = unicodedata.name(ch, "UNKNOWN").split()[0]
            s = {"CJK": "chinese", "HANGUL": "hangul", "HIRAGANA": "japanese",
                 "KATAKANA": "japanese"}.get(s, s.lower())
            counts[s] = counts.get(s, 0) + 1
    return max(counts, key=counts.get) if counts else "latin"


_INDIC_FIX = {"ca": "cha", "cha": "chha", "ssa": "sha", "nna": "na", "tta": "ta",
              "ttha": "tha", "dda": "da", "ddha": "dha", "nga": "nga", "nya": "nya",
              "yya": "ya", "rra": "ra", "lla": "la", "llla": "la", "qa": "qa"}


def _indic(text):
    """Romanise an Indic abugida (Devanagari, Bengali, Gurmukhi, Gujarati, ...).

    Built from Unicode character names, so every Indic block is handled the same way.
    Each consonant carries an inherent 'a' unless a vowel sign or virama follows.
    Plain character mapping drops it ('srma'); this restores it, then applies the
    standard Hindi schwa-deletion rule -- drop the inherent 'a' word-finally, and
    between a vowel and a consonant+vowel -- giving 'sharma', 'maya', 'acharya'."""
    vmap = {"aa": "a", "ii": "i", "uu": "u", "vocalicr": "ri"}
    words = []
    for word in text.split():
        units = []                        # [consonant stem, vowel, carries inherent a]
        for ch in word:
            name = unicodedata.name(ch, "")
            if " LETTER " in name:
                base = name.split(" LETTER ")[1].lower().replace(" ", "")
                if base in {"a", "aa", "i", "ii", "u", "uu", "e", "ai", "o", "au", "vocalicr"}:
                    units.append(["", vmap.get(base, base), False])
                    continue
                base = _INDIC_FIX.get(base, base)
                units.append([base[:-1] if base.endswith("a") else base, "a", True])
            elif "VOWEL SIGN" in name and units:
                v = name.split("VOWEL SIGN ")[1].lower().replace(" ", "")
                units[-1][1], units[-1][2] = vmap.get(v, v), False
            elif "VIRAMA" in name and units:
                units[-1][1], units[-1][2] = "", False
            elif ("ANUSVARA" in name or "CANDRABINDU" in name) and units:
                units[-1][1] += "n"
            elif "VISARGA" in name and units:
                units[-1][1] += "h"
            elif ch.isascii():
                units.append([ch, "", False])
        n = len(units)
        for i in range(n - 1, 0, -1):          # schwa deletion, right to left
            u = units[i]
            if not u[2]:
                continue
            if i == n - 1:
                after_cluster = units[i - 1][1] == "" and units[i - 1][0]
                if not after_cluster:
                    u[1] = ""
                continue
            if units[i - 1][1] != "" and units[i + 1][0] and units[i + 1][1]:
                u[1] = ""
        words.append("".join(c + v for c, v, _ in units))
    return " ".join(w for w in words if w)


INDIC = {"devanagari", "bengali", "gurmukhi", "gujarati", "oriya", "tamil", "telugu",
         "kannada", "malayalam", "sinhala"}


# Conventional romanised spellings of Korean surnames (first syllable of a name).
KOREAN_SURNAMES = {
    "이": "Lee", "리": "Ri", "김": "Kim", "박": "Park", "최": "Choi", "정": "Jung",
    "강": "Kang", "조": "Cho", "윤": "Yoon", "장": "Jang", "임": "Lim", "한": "Han",
    "오": "Oh", "신": "Shin", "서": "Seo", "권": "Kwon", "황": "Hwang", "안": "Ahn",
    "송": "Song", "류": "Ryu", "유": "Yoo", "홍": "Hong", "전": "Jeon", "고": "Ko",
    "문": "Moon", "양": "Yang", "손": "Son", "배": "Bae", "백": "Baek", "허": "Heo",
    "노": "Noh", "남": "Nam", "심": "Shim", "곽": "Kwak", "성": "Sung", "차": "Cha",
    "주": "Joo", "우": "Woo", "구": "Koo", "민": "Min", "나": "Na", "진": "Jin",
    "지": "Ji", "엄": "Um", "변": "Byun", "채": "Chae", "원": "Won", "천": "Chun",
    "방": "Bang", "공": "Kong", "현": "Hyun", "함": "Ham", "여": "Yeo", "추": "Choo",
    "도": "Do", "석": "Seok", "선": "Sun", "설": "Seol", "마": "Ma", "길": "Gil",
    "연": "Yeon", "표": "Pyo", "명": "Myung", "기": "Ki", "반": "Ban", "왕": "Wang",
    "금": "Keum", "옥": "Ok", "인": "In", "맹": "Maeng", "모": "Mo", "탁": "Tak",
    "국": "Kook", "용": "Yong", "경": "Kyung", "봉": "Bong",
    "황보": "Hwangbo", "남궁": "Namgung", "선우": "Sunwoo", "제갈": "Jegal", "독고": "Dokgo",
}
_TWO_SYLLABLE_SURNAMES = ("황보", "남궁", "선우", "제갈", "독고")
CHINESE_READING = {"china", "taiwan", "hong kong", "macau", "macao", "singapore"}
KOREA = {"south korea", "north korea", "korea republic of", "republic of korea", "korea"}


def _hangul(text):
    """Syllable by syllable, surname in its conventional spelling: 이정은 -> Lee Jeong Eun."""
    words = []
    for w in text.split():
        sur = next((k for k in _TWO_SYLLABLE_SURNAMES if w.startswith(k)), w[:1])
        rest = w[len(sur):]
        if sur in KOREAN_SURNAMES and rest:
            words.append(KOREAN_SURNAMES[sur])
            words += [_anyascii(c).capitalize() for c in rest]
        else:
            words += [_anyascii(c).capitalize() for c in w]
    return " ".join(x for x in words if x)


def romanise(text, script, context=None):
    """(romanised text, method) -- or ('', reason) when a reading would mislead.

    context = {"countries": {...}, "scripts": {...}} from the same listing, used to
    decide how Chinese characters are read. Kanji (Japanese) and hanja (Korean) look
    Chinese but read differently: reading them as Mandarin gives nonsense ('Inoue
    Kazuhiro' -> 'Jing Shang He Guang'). In a Japanese or Korean listing they are
    skipped -- the listing's kana / Hangul alias carries the real reading."""
    ctx = context or {"countries": set(), "scripts": set()}
    if script in INDIC:
        r = _indic(text)
        return (r.title(), "indic rules") if r else ("", "")
    if _anyascii is None:
        return "", "anyascii not installed"
    if script == "hangul":
        return _hangul(text), "hangul syllables + Korean surname convention"
    if script == "chinese":
        japanese = "japanese" in ctx["scripts"] or "japan" in ctx["countries"]
        korean = "hangul" in ctx["scripts"] or bool(ctx["countries"] & KOREA)
        if japanese or korean:
            return "", "skipped: kanji/hanja - the kana/Hangul alias gives the reading"
        r = " ".join(_anyascii(c).capitalize() for c in text if not c.isspace())
        return r, ("pinyin" if ctx["countries"] & CHINESE_READING else "pinyin, reading unconfirmed")
    r = _anyascii(text)
    r = re.sub(r"[^\w\s'\-.]", " ", r)
    r = re.sub(r"\s+", " ", r).strip()
    if script == "japanese":
        return r.title(), "kana"
    conf = "anyascii" if script in {"cyrillic", "greek", "thai", "armenian", "georgian"} \
        else "anyascii, low confidence"
    return r, conf


# --------------------------------------------------------------- the parser --
def infer_type(name, extras, ref="", reason=""):
    """A name that matches a country is only a COUNTRY listing when it carries no
    reference number and no personal details, or its reason is jurisdiction-level
    (FATF / AML-CFT). "Hong Kong" is also a person's name (surname Kong, given name
    Hong) -- those listings have a reference number, a DOB and career notes."""
    toks = set(re.split(r"[^a-z0-9]+", name.lower())) - {""}
    personal = bool(extras.get("DOB") or extras.get("Position") or first(extras, "PlaceOfBirth"))
    jurisdiction = bool(re.search(r"AML|CFT|FATF|jurisdiction|high-risk|monitoring", reason, re.I))
    if name.lower().strip() in COUNTRIES and (jurisdiction or (not ref and not personal)):
        return "country"
    if toks & COMPANY_WORDS or first(extras, "Company Name"):
        return "organization"
    return "individual"


def parse_listing(text):
    """One LexisNexis listing -> dict of everything the output needs."""
    t = text or ""
    head = t[:t.find("Address Information")] if "Address Information" in t else t
    name = clean((re.search(r"Name\s*:\s*(.*?)(?=\s{2,}Reference No|\s{2,}Reason\s*:|\s{2,}Notes\s*:|$)",
                            head, re.S) or [None, ""])[1])
    # An empty reference number is followed directly by the next label
    # ("Reference No.:   Reason: ..."), so only a label-free token counts.
    ref = (re.search(r"Reference No\.?\s*:\s*(\S*)", head) or [None, ""])[1]
    ref = "" if ref.endswith(":") else clean(ref)
    reason = clean((re.search(r"Reason\s*:(.*?)(?=\s*Notes\s*:|$)", head, re.S) or [None, ""])[1])

    addr_sec = section(t, "Address Information", ["AKA Listing", "Additional Information"])
    addresses = []
    for block in split_blocks(addr_sec):
        d = labelled(block, ADDRESS_LABELS)
        street = ", ".join(v for k in ("Street 1", "Street 2", "Street 3", "Street")
                           for v in d.get(k, []) if v)
        a = OrderedDict((k, v) for k, v in (
            ("Street", street), ("City", first(d, "City")),
            ("State", first(d, "State", "Province")), ("Postal Code", first(d, "Postal Code")),
            ("Country", first(d, "Country"))) if v)
        if a:
            addresses.append(a)
    addresses = dedupe(addresses)

    aka_sec = section(t, "AKA Listing", ["Additional Information"])
    aliases = []
    for block in split_blocks(aka_sec):
        d = labelled(block, AKA_LABELS)
        full = first(d, "Full")
        if not full:
            full = " ".join(x for x in (first(d, "First"), first(d, "Middle"), first(d, "Last")) if x)
        if full and full.lower() != name.lower():
            aliases.append(full)
    aliases = dedupe(aliases)

    extra_sec = section(t, "Additional Information", [])
    extras = OrderedDict()
    for block in split_blocks(extra_sec):
        for k, vs in labelled(block, EXTRA_LABELS).items():
            extras.setdefault(k, []).extend(vs)
    dobs = dedupe([v for v in extras.get("DOB", []) if v])
    pob = dedupe([v for k in ("PlaceOfBirth", "Place of Birth") for v in extras.get(k, []) if v])
    return dict(name=name, ref=ref, reason=reason, addresses=addresses, aliases=aliases,
                dobs=dobs, pob=pob,
                citizenship=dedupe([v for v in extras.get("Citizenship", []) if v]),
                nationality=dedupe([v for v in extras.get("Nationality", []) if v]),
                position=dedupe([v for v in extras.get("Position", []) if v]),
                etype=infer_type(name, extras, ref, reason), recognised=bool(name))


def expand(p):
    """Main record + variants: every name x DOB x address."""
    context = {"countries": {a.get("Country", "").lower() for a in p["addresses"]}
               | {c.lower() for c in p["citizenship"] + p["nationality"]},
               "scripts": {script_of(a) for a in [p["name"]] + p["aliases"]}}
    names = [(p["name"], "main", "")]
    for alias in [p["name"]] + p["aliases"]:
        sc = script_of(alias)
        if alias != p["name"]:
            names.append((alias, "alias", sc if sc != "latin" else ""))
        if sc not in ("latin", "chinese telegraph code"):
            rom, how = romanise(alias, sc, context)
            if rom and rom.lower() not in {n[0].lower() for n in names}:
                names.append((rom, "romanised", f"{sc} '{alias}', {how}"))
            elif not rom and how and alias != p["name"]:
                names[-1] = (alias, "alias", f"{sc} ({how})")
    dobs = p["dobs"] or [""]
    addrs = p["addresses"] or [OrderedDict()]
    rows = []
    for nm, kind, note in names:
        for dob in dobs:
            for addr in addrs:
                f = [("Listed Name", nm), ("Entity Type (inferred)", p["etype"])]
                if kind == "alias":
                    f.append(("Alias Of", p["name"]))
                    if note:
                        f.append(("Name Script", note))
                elif kind == "romanised":
                    f += [("Alias Of", p["name"]), ("Romanised From", note)]
                f.append(("Reference No.", p["ref"]))
                f += list(addr.items())
                f.append(("DOB", dob))
                f.append(("Place of Birth", "; ".join(p["pob"])))
                f.append(("Citizenship", "; ".join(p["citizenship"])))
                f.append(("Nationality", "; ".join(p["nationality"])))
                if INCLUDE_REASON:
                    f.append(("Reason", p["reason"]))
                if INCLUDE_POSITION:
                    f.append(("Position", "; ".join(p["position"])))
                rows.append("  ".join(f"{k}: {v}" for k, v in f if v))
    return dedupe(rows)


def suffix(i):
    """0 -> a, 25 -> z, 26 -> aa ..."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = string.ascii_lowercase[r] + s
    return s


# ------------------------------------------------------------------- excel --
def find_column(ws):
    """Column holding the listings: A unless another column clearly holds them."""
    best, score = 1, -1
    for col in range(1, (ws.max_column or 1) + 1):
        n = sum(1 for (v,) in ws.iter_rows(min_col=col, max_col=col, values_only=True)
                if isinstance(v, str) and "Name:" in v and ("Address Information" in v or "Reference No" in v))
        if n > score or (n == score and col == 1):
            best, score = col, n
    return best


def run(src, dst):
    wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    col = find_column(ws)
    values = [r[0] for r in ws.iter_rows(min_col=col, max_col=col, values_only=True)]
    if values and not (isinstance(values[0], str) and "Name:" in values[0]):
        values = values[1:]                                  # header row

    out = openpyxl.Workbook()
    sh = out.active
    sh.title = "Parsed"
    sh.append(["ID", "Parsed"])
    stats = dict(listings=0, rows=0, empty=0, unrecognised=0)
    for n, raw in enumerate(values, start=1):
        if raw is None or not str(raw).strip():
            stats["empty"] += 1
            continue
        stats["listings"] += 1
        p = parse_listing(str(raw))
        rows = expand(p) if p["recognised"] else [f"UNRECOGNISED FORMAT: {str(raw)[:300]}"]
        stats["unrecognised"] += not p["recognised"]
        for i, text in enumerate(rows):
            sh.append([f"{n}{suffix(i)}", ILLEGAL_CHARACTERS_RE.sub("", text)])
            stats["rows"] += 1

    sh.column_dimensions["A"].width = 9
    sh.column_dimensions["B"].width = 160
    sh.freeze_panes = "A2"
    for c in sh[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="15181D")
    for row in sh.iter_rows(min_row=2):
        row[0].alignment = Alignment(vertical="top")
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    out.save(dst)
    stats["column"] = openpyxl.utils.get_column_letter(col)
    return stats


def main():
    if len(sys.argv) >= 2:
        src = sys.argv[1]
        dst = sys.argv[2] if len(sys.argv) >= 3 else os.path.splitext(src)[0] + " - parsed.xlsx"
        s = run(src, dst)
        print(f"{s['listings']} listings (column {s['column']}) -> {s['rows']} rows"
              f"  | empty skipped {s['empty']}  | unrecognised {s['unrecognised']}\n-> {dst}")
        return
    import tkinter as tk
    from tkinter import filedialog, messagebox
    root = tk.Tk()
    root.withdraw()
    src = filedialog.askopenfilename(title="Choose the LexisNexis Excel file",
                                     filetypes=[("Excel", "*.xlsx *.xlsm"), ("All files", "*.*")])
    if not src:
        return
    dst = filedialog.asksaveasfilename(title="Save the parsed file as",
                                       initialfile=os.path.splitext(os.path.basename(src))[0] + " - parsed.xlsx",
                                       defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
    if not dst:
        return
    try:
        s = run(src, dst)
    except Exception as exc:                                  # noqa: BLE001
        messagebox.showerror("BLNS parser", f"Failed: {type(exc).__name__}: {exc}")
        return
    messagebox.showinfo("BLNS parser",
                        f"Done.\n\n{s['listings']} listings (column {s['column']})\n"
                        f"{s['rows']} output rows\n{s['empty']} empty rows skipped\n"
                        f"{s['unrecognised']} unrecognised\n\nSaved to:\n{dst}")


if __name__ == "__main__":
    main()
