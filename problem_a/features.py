"""Shared normalization, multi-pass blocking, and 25 pairwise features for Problem A."""

from __future__ import annotations

from collections import Counter, defaultdict
import datetime
from difflib import SequenceMatcher
import re
import unicodedata

import numpy as np
import pandas as pd

FEATURE_NAMES: tuple[str, ...] = (
    "both_names_present_count",
    "dedup_exact",
    "core_char3_jaccard",
    "core_char3_containment",
    "prefix_truncation",
    "dedup_seq_ratio",
    "tok_idf_jaccard",
    "tok_idf_diff_sum",
    "tok_sym_diff_count",
    "first_tok_match",
    "last_tok_match",
    "dedup_len_ratio",
    "legal_form_match",
    "jur_match",
    "city_match",
    "street_match",
    "inc_year_match",
    "inc_ymd_match",
    "ref_match",
    "comp_max_a_gap",
    "comp_max_b_gap",
    "comp_log_cnt_a",
    "comp_log_cnt_b",
    "meta_conflict_count",
    "meta_support_count",
)

_LEGAL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bkabushik\w*\s+kaisha\b", "kk"),
    (r"\baktiengesellschaft\b", "ag"),
    (r"\b(?:private|pvt|p)\s+(?:limited|ltd|limietd|lltd)\b", "pvt_ltd"),
    (r"\b(?:pte|pet|pty)\s+(?:limited|ltd|limietd|lltd)\b", "pte_ltd"),
    (r"\bco\s+(?:limited|ltd|limietd|lltd)\b", "co_ltd"),
    (r"\bsdn\s+bhd\b", "sdn_bhd"),
    (r"\bsp\s+z\s+oo\b", "sp_zoo"),
    (r"\b(?:corporation|corp)\b", "corp"),
    (r"\b(?:incorporated|inc)\b", "inc"),
    (r"\b(?:limited|ltd|limietd|lltd)\b", "ltd"),
    (
        r"\b(gmbh|sarl|sas|spa|ltda|plc|llc|fze|sa|sl|nv|bv|ag|kk|ab|oy|sro|kft|aps)\b",
        r"\1",
    ),
)
_LEGAL_RE: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p + r"$"), c) for p, c in _LEGAL_PATTERNS
)
_GLUED_LEGAL_RE = re.compile(r"^([a-z]{3,})(pteltd|pvtltd|coltd|pte|pvt)$")
_NON_ALNUM = re.compile(r"[^a-z0-9/ ]")
_SPACES = re.compile(r"\s+")
_DEDUP_CHARS = re.compile(r"(.)\1+")
_YEAR_ONLY = re.compile(r"^(18\d{2}|19\d{2}|20\d{2})$")
_ISO_DATE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")
_SLASH_DATE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_TEXT_DATE = re.compile(r"^(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})$")
_ANY_YEAR = re.compile(r"\b(18\d{2}|19\d{2}|20\d{2})\b")
_REF_DIGITS = re.compile(r"(\d{5,})")

_WORD_REPL: dict[str, str] = {
    "intl": "international",
    "int": "international",
    "o/s": "overseas",
    "os": "overseas",
    "bros": "brothers",
    "bors": "brothers",
    "brothrs": "brothers",
    "engg": "engineering",
    "eng": "engineering",
    "pharma": "pharmaceuticals",
    "phrama": "pharmaceuticals",
    "tech": "technologies",
    "elec": "electronics",
    "elecrtonics": "electronics",
    "chem": "chemicals",
    "cheicals": "chemicals",
    "mfg": "manufacturing",
    "infra": "infrastructure",
    "infrastruucture": "infrastructure",
    "ent": "enterprises",
    "ind": "industries",
    "inds": "industries",
    "nds": "industries",
    "natl": "national",
    "cemnt": "cement",
    "grantie": "granite",
    "svcs": "services",
    "grp": "group",
    "co": "company",
}
_CONNECTORS: frozenset[str] = frozenset({"and", "of", "the", "company"})
_MONTHS: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def _to_ascii(s: str) -> str:
    if s.isascii():
        return s
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


def _is_valid_date(y: int, mo: int, d: int) -> bool:
    if y < 1800 or y > 2030:
        return False
    try:
        datetime.date(y, mo, d)
        return True
    except ValueError:
        return False


def norm_name(s: str) -> tuple[str, str, str, tuple[str, ...]]:
    """Normalize company name, extract canonical legal form, and tokenize."""
    if not isinstance(s, str) or not s.strip():
        return "", "", "", ()
    x = (
        _to_ascii(s)
        .lower()
        .strip()
        .replace("o/s", " overseas ")
        .replace("&", " and ")
        .replace(".", "")
        .replace(",", " ")
        .replace("-", " ")
    )
    x = _SPACES.sub(" ", _NON_ALNUM.sub(" ", x)).strip()
    if not x:
        return "", "", "", ()

    raw_toks = x.split()
    split_toks: list[str] = []
    for idx, t in enumerate(raw_toks):
        if t in ("pteltd", "pvtltd", "coltd"):
            split_toks.extend((t[:3], "ltd"))
        elif idx >= len(raw_toks) - 2:
            m = _GLUED_LEGAL_RE.match(t)
            if m:
                stem, suf = m.group(1), m.group(2)
                split_toks.append(stem)
                if suf in ("pteltd", "pvtltd", "coltd"):
                    split_toks.extend((suf[:3], "ltd"))
                else:
                    split_toks.append(suf)
            else:
                split_toks.append(t)
        else:
            split_toks.append(t)
    x = " ".join(split_toks)

    legal = ""
    for pat, canon in _LEGAL_RE:
        m = pat.search(x)
        if m:
            legal = canon if not canon.startswith("\\") else m.group(1)
            x = x[: m.start()].strip()
            break

    if not legal:
        xn = x.replace(" ", "")
        for suf, canon in (
            ("incorporated", "inc"),
            ("corporation", "corp"),
            ("limited", "ltd"),
            ("aktiengesellschaft", "ag"),
        ):
            if xn.endswith(suf) and len(xn) > len(suf) + 2:
                legal = canon
                rem = len(xn) - len(suf)
                cnt, out = 0, []
                for ch in x:
                    if ch != " ":
                        if cnt >= rem:
                            break
                        cnt += 1
                    out.append(ch)
                x = "".join(out).strip()
                break

    toks = tuple(_WORD_REPL.get(t, t) for t in x.split())
    core = " ".join(toks)
    core_toks = tuple(t for t in toks if t not in _CONNECTORS)
    return core, core.replace(" ", ""), legal, core_toks


def parse_date(s: str) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    """Parse and calendar-validate incorporation date strings."""
    if not isinstance(s, str):
        return 0, ()
    s = s.strip()
    if not s or s == "-":
        return 0, ()
    if _YEAR_ONLY.match(s):
        return int(s), ()

    m = _ISO_DATE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return (y, ((y, mo, d),)) if _is_valid_date(y, mo, d) else (0, ())

    m = _SLASH_DATE.match(s)
    if m:
        p1, p2, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        cands: list[tuple[int, int, int]] = []
        if _is_valid_date(y, p1, p2):
            cands.append((y, p1, p2))
        if p1 != p2 and _is_valid_date(y, p2, p1):
            cands.append((y, p2, p1))
        return (y, tuple(cands)) if cands else (0, ())

    m = _TEXT_DATE.match(s)
    if m and m.group(2)[:3].lower() in _MONTHS:
        y, mo, d = int(m.group(3)), _MONTHS[m.group(2)[:3].lower()], int(m.group(1))
        return (y, ((y, mo, d),)) if _is_valid_date(y, mo, d) else (0, ())

    m = _ANY_YEAR.search(s)
    return (int(m.group(1)), ()) if m else (0, ())


def parse_loc(city: str, addr: str) -> tuple[str, str]:
    """Normalize ASCII city and street address, repairing swapped fields."""
    c = (
        _to_ascii(city).strip().lower()
        if isinstance(city, str) and city.strip()
        else ""
    )
    ad = (
        _to_ascii(addr).strip().lower()
        if isinstance(addr, str) and addr.strip()
        else ""
    )

    c_has_d = any(ch.isdigit() for ch in c)
    ad_has_d = any(ch.isdigit() for ch in ad)
    if ("," in c or c_has_d) and not ad_has_d:
        c, ad = ad, c

    if ad and "," not in ad and not any(ch.isdigit() for ch in ad):
        if not c:
            c = ad
        ad = ""

    if not c and "," in ad:
        c = ad.split(",")[-1].strip()

    street = _SPACES.sub(" ", ad) if ad else ""
    return c, street


def parse_ref(s: str) -> str:
    """Extract numeric registry reference core for cross-register matching."""
    if not isinstance(s, str) or not s.strip():
        return ""
    m = _REF_DIGITS.search(s)
    return m.group(1) if m else s.strip().lower()


def char3(s: str) -> frozenset[str]:
    """Compute character 3-gram frozenset."""
    if len(s) < 3:
        return frozenset((s,)) if s else frozenset()
    return frozenset(s[i : i + 3] for i in range(len(s) - 2))


def preprocess(df: pd.DataFrame) -> dict:
    """Precompute normalized fields and 3-gram sets for all rows in a register."""
    n = len(df)
    ids = df["record_id"].astype(str).str.strip().values
    jurs = df["jurisdiction"].fillna("").astype(str).str.strip().str.upper().values
    names = df["name"].values
    cities = df["city"].values
    addrs = df["address_line"].values
    incs = df["incorporated"].values
    refs = df["registry_ref"].values

    cores, nospaces, dedups, legals, tok_list, c3_list = [], [], [], [], [], []
    years, ymds, clean_cities, clean_streets, clean_refs = [], [], [], [], []

    for i in range(n):
        c, ns, lg, tk = norm_name(names[i])
        dd = _DEDUP_CHARS.sub(r"\1", ns) if ns else ""
        cores.append(c)
        nospaces.append(ns)
        dedups.append(dd)
        legals.append(lg)
        tok_list.append(tk)
        c3_list.append(char3(dd))
        y, ymd = parse_date(incs[i])
        years.append(y)
        ymds.append(ymd)
        cc, st = parse_loc(cities[i], addrs[i])
        clean_cities.append(cc)
        clean_streets.append(st)
        clean_refs.append(parse_ref(refs[i]))

    return {
        "n": n,
        "id": ids,
        "jur": jurs,
        "core": cores,
        "nospace": nospaces,
        "dedup": dedups,
        "legal": legals,
        "toks": tok_list,
        "c3": c3_list,
        "year": years,
        "ymd": ymds,
        "city": clean_cities,
        "street": clean_streets,
        "ref": clean_refs,
    }


def compute_tok_idf(pa: dict, pb: dict) -> dict[str, float]:
    """Compute corpus-level IDF weights over normalized core tokens."""
    tok_df: Counter[str] = Counter()
    for tk in pa["toks"]:
        tok_df.update(set(tk))
    for tk in pb["toks"]:
        tok_df.update(set(tk))
    total_docs = pa["n"] + pb["n"]
    return {
        t: float(np.log((total_docs + 1.0) / (df + 1.0))) for t, df in tok_df.items()
    }


def _block_keys(dd: str) -> tuple[tuple[str, str], ...]:
    if not dd:
        return ()
    keys: list[tuple[str, str]] = []
    if len(dd) >= 4:
        keys.append(("p", dd[:4]))
        keys.append(("s", "".join(sorted(dd[:4]))))
    else:
        keys.append(("p", dd))
    if len(dd) >= 8:
        keys.append(("e", dd[:2] + dd[-4:]))
    return tuple(keys)


def generate_candidates(pa: dict, pb: dict) -> tuple[np.ndarray, np.ndarray]:
    """Multi-pass blocking with char-3gram filtering and non-name rescue passes."""
    idx_b: dict[tuple, list[int]] = defaultdict(list)
    idx_b_all: dict[tuple, list[int]] = defaultdict(list)
    ref_b: dict[str, list[int]] = defaultdict(list)
    street_b: dict[str, list[int]] = defaultdict(list)
    ymd_b: dict[tuple, list[int]] = defaultdict(list)
    ymd_b_all: dict[tuple, list[int]] = defaultdict(list)

    for bi in range(pb["n"]):
        jb = pb["jur"][bi]
        for k in _block_keys(pb["dedup"][bi]):
            idx_b[(k, jb)].append(bi)
            idx_b_all[k].append(bi)
        if pb["ref"][bi]:
            ref_b[pb["ref"][bi]].append(bi)
        if pb["street"][bi]:
            street_b[pb["street"][bi]].append(bi)
        for d in pb["ymd"][bi]:
            ymd_b[(jb, d)].append(bi)
            ymd_b_all[d].append(bi)

    cand_a: list[int] = []
    cand_b: list[int] = []
    jur_a, jur_b = pa["jur"], pb["jur"]
    c3_a, c3_b = pa["c3"], pb["c3"]
    dd_a = pa["dedup"]

    for ai in range(pa["n"]):
        ja = jur_a[ai]
        cands: set[int] = set()
        for k in _block_keys(dd_a[ai]):
            if ja:
                cands.update(idx_b.get((k, ja), ()))
                cands.update(idx_b.get((k, ""), ()))
            else:
                cands.update(idx_b_all.get(k, ()))

        ac3 = c3_a[ai]
        la3 = len(ac3)
        kept: set[int] = set()
        if ac3:
            for bi in cands:
                bc3 = c3_b[bi]
                if not bc3:
                    continue
                inter = len(ac3 & bc3)
                if inter == 0:
                    continue
                lb3 = len(bc3)
                min_len = la3 if la3 < lb3 else lb3
                if (
                    inter * 100 >= 62 * min_len
                    or inter * 100 >= 44 * (la3 + lb3 - inter)
                ):
                    kept.add(bi)

        if pa["ref"][ai]:
            for bi in ref_b.get(pa["ref"][ai], ()):
                if not (ja and jur_b[bi] and ja != jur_b[bi]):
                    kept.add(bi)
        if pa["street"][ai]:
            for bi in street_b.get(pa["street"][ai], ()):
                if not (ja and jur_b[bi] and ja != jur_b[bi]):
                    kept.add(bi)

        has_extra_a = bool(ja or pa["city"][ai] or pa["street"][ai] or dd_a[ai])
        if has_extra_a:
            for d in pa["ymd"][ai]:
                if ja:
                    kept.update(ymd_b.get((ja, d), ()))
                    kept.update(ymd_b.get(("", d), ()))
                else:
                    for bi in ymd_b_all.get(d, ()):
                        if pb["city"][bi] or pb["street"][bi] or pb["dedup"][bi]:
                            kept.add(bi)

        for bi in kept:
            cand_a.append(ai)
            cand_b.append(bi)

    return np.array(cand_a, dtype=np.int32), np.array(cand_b, dtype=np.int32)


def build_features(
    ca: np.ndarray,
    cb: np.ndarray,
    pa: dict,
    pb: dict,
    tok_idf: dict[str, float],
) -> np.ndarray:
    """Compute the 25 pairwise and group-relative competition features."""
    m = len(ca)
    X = np.zeros((m, len(FEATURE_NAMES)), dtype=np.float32)
    if m == 0:
        return X

    dd_a, dd_b = pa["dedup"], pb["dedup"]
    c3_a, c3_b = pa["c3"], pb["c3"]
    tk_a, tk_b = pa["toks"], pb["toks"]
    lg_a, lg_b = pa["legal"], pb["legal"]
    jr_a, jr_b = pa["jur"], pb["jur"]
    ct_a, ct_b = pa["city"], pb["city"]
    st_a, st_b = pa["street"], pb["street"]
    yr_a, yr_b = pa["year"], pb["year"]
    yd_a, yd_b = pa["ymd"], pb["ymd"]
    rf_a, rf_b = pa["ref"], pb["ref"]

    sm = SequenceMatcher(None)

    for i in range(m):
        ai = int(ca[i])
        bi = int(cb[i])
        da, db = dd_a[ai], dd_b[bi]
        X[i, 0] = (1.0 if da else 0.0) + (1.0 if db else 0.0)

        if da and db:
            if da == db:
                X[i, 1:6] = 1.0
            else:
                ac3, bc3 = c3_a[ai], c3_b[bi]
                inter = len(ac3 & bc3)
                la, lb = len(ac3), len(bc3)
                X[i, 2] = inter / (la + lb - inter) if (la + lb - inter) else 0.0
                X[i, 3] = inter / (la if la < lb else lb) if (la and lb) else 0.0
                shorter, longer = (da, db) if len(da) <= len(db) else (db, da)
                X[i, 4] = 1.0 if longer.startswith(shorter) else 0.0
                sm.set_seqs(da, db)
                X[i, 5] = sm.ratio()

            ta, tb = tk_a[ai], tk_b[bi]
            sa, sb = set(ta), set(tb)
            common = sa & sb
            diff = sa ^ sb
            idf_all = sum(tok_idf.get(t, 5.0) for t in (sa | sb))
            idf_com = sum(tok_idf.get(t, 5.0) for t in common)
            idf_dif = sum(tok_idf.get(t, 5.0) for t in diff)
            X[i, 6] = idf_com / idf_all if idf_all > 0 else 0.0
            X[i, 7] = idf_dif
            X[i, 8] = float(len(diff))
            X[i, 9] = (
                1.0
                if (ta and tb and ta[0] == tb[0])
                else (0.5 if (ta and tb and ta[0][:4] == tb[0][:4]) else 0.0)
            )
            X[i, 10] = (
                1.0
                if (ta and tb and ta[-1] == tb[-1])
                else (
                    0.5
                    if (
                        ta
                        and tb
                        and (ta[-1].startswith(tb[-1]) or tb[-1].startswith(ta[-1]))
                    )
                    else 0.0
                )
            )
            X[i, 11] = min(len(da), len(db)) / max(len(da), len(db))
        else:
            X[i, 2:12] = np.nan

        la, lb = lg_a[ai], lg_b[bi]
        X[i, 12] = (1.0 if la == lb else -1.0) if (la and lb) else 0.0

        ja, jb = jr_a[ai], jr_b[bi]
        X[i, 13] = (1.0 if ja == jb else -1.0) if (ja and jb) else 0.0

        cta, ctb = ct_a[ai], ct_b[bi]
        if cta and ctb:
            if cta == ctb:
                X[i, 14] = 1.0
            elif (len(cta) == 3 and ctb.startswith(cta)) or (
                len(ctb) == 3 and cta.startswith(ctb)
            ):
                X[i, 14] = 0.8
            else:
                X[i, 14] = -1.0

        sta, stb = st_a[ai], st_b[bi]
        X[i, 15] = (1.0 if sta == stb else -1.0) if (sta and stb) else 0.0

        ya, yb = yr_a[ai], yr_b[bi]
        X[i, 16] = (1.0 if ya == yb else -1.0) if (ya and yb) else 0.0

        yda, ydb = yd_a[ai], yd_b[bi]
        if yda and ydb:
            X[i, 17] = 1.0 if any(d in ydb for d in yda) else -1.0

        # Bonus-only registry_ref (never penalized if unseen files use independent ref numbers)
        rfa, rfb = rf_a[ai], rf_b[bi]
        X[i, 18] = 1.0 if (rfa and rfb and rfa == rfb) else 0.0

    base_sim = np.nan_to_num(X[:, 5], nan=0.0)
    df_g = pd.DataFrame({"a": ca, "b": cb, "s": base_sim})
    X[:, 19] = df_g.groupby("a")["s"].transform("max").values - base_sim
    X[:, 20] = df_g.groupby("b")["s"].transform("max").values - base_sim
    X[:, 21] = np.log1p(df_g.groupby("a")["s"].transform("count").values)
    X[:, 22] = np.log1p(df_g.groupby("b")["s"].transform("count").values)

    # Conflict count excludes registry_ref so independent ref IDs cannot hurt unseen files
    X[:, 23] = (
        (X[:, 13] == -1).astype(np.float32)
        + (X[:, 14] == -1).astype(np.float32)
        + (X[:, 15] == -1).astype(np.float32)
        + (X[:, 16] == -1).astype(np.float32)
        + (X[:, 17] == -1).astype(np.float32)
    )
    X[:, 24] = (
        (X[:, 14] > 0).astype(np.float32)
        + (X[:, 15] == 1).astype(np.float32)
        + (X[:, 16] == 1).astype(np.float32)
        + (X[:, 17] == 1).astype(np.float32)
        + (X[:, 18] == 1).astype(np.float32)
    )
    return X
