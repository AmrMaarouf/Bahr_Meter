"""
Arabic text normalization and dataset guide helpers for Bahr_Meter lookup.

Normalization logic mirrors Second_Phase/ASR/Grounding.py so standalone Docker
builds and monorepo imports produce identical *_clean lookup keys.
"""

import ast
import math
import re
import unicodedata

import numpy as np
import pandas as pd

INVISIBLE_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF\u00AD]")
TATWEEL = "\u0640"
QURANIC_SUKUN = "\u06E1"
SUKUN = "\u0652"
SHADDA = "\u0651"

# 8 standard Arabic diacritics: tanwin (fath, damm, kasr), fatha, damma, kasra, shadda, sukun
STD_DIAC = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652"
STD_DIAC_SET = set(STD_DIAC)

ALL_DIAC_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
LOST_HAMZA_RE = re.compile(r"(^|[\s\u064B-\u0650\u0652])\u0650")
ORPHAN_DIAC_RE = re.compile(rf"(^|\s)[{STD_DIAC}]+")
DIAC_CLUSTER_RE = re.compile(rf"[{STD_DIAC}]+")

NON_ARABIC_PLAIN_RE = re.compile(r"[^\u0621-\u064A\s]")
NON_ARABIC_DIAC_RE = re.compile(rf"[^\u0621-\u064A{STD_DIAC}\s]")
MULTI_SPACE_RE = re.compile(r"\s+")

# Character variants normalized in both diacritized and plain modes
VARIANT_LETTERS_MAP = str.maketrans({
    "\u06CC": "\u064A",  # (ی) -> (ي)
    "\u06A9": "\u0643",  # (ک) -> (ك)
    "\u06C1": "\u0647",  # (ہ) -> (ه)
    "\u06D5": "\u0647",  # (ە) -> (ه)
    "\u0671": "\u0627",  # (ٱ) -> (ا)
})

# Letter unification used ONLY for diacritic-free ASR/dataset lookup
LOOKUP_LETTERS_MAP = str.maketrans({
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0622": "\u0627",  # آ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
    "\u0649": "\u064A",  # ى -> ي
    "\u0629": "\u0647",  # ة -> ه
})


def _normalize_diac_cluster(match: re.Match) -> str:
    """Keep at most one shadda (always first) followed by the last vowel/sukun."""
    cluster = match.group(0)
    has_shadda = SHADDA in cluster
    vowels = [c for c in cluster if c != SHADDA]
    vowel = vowels[-1] if vowels else ""
    return (SHADDA if has_shadda else "") + vowel


def _is_missing(text) -> bool:
    return text is None or (isinstance(text, float) and math.isnan(text))


def clean_text(
    text,
    keep_diacritics: bool = True,
    fix_lost_hamza: bool = True,
    unify_letters: bool = False,
) -> str:
    """Normalize Arabic verse text with optional diacritic stripping and letter unification."""
    if _is_missing(text):
        return ""

    s = unicodedata.normalize("NFKC", str(text))
    s = INVISIBLE_RE.sub("", s)
    s = s.replace(TATWEEL, "").replace(QURANIC_SUKUN, SUKUN)
    s = s.translate(VARIANT_LETTERS_MAP)

    if fix_lost_hamza:
        s = LOST_HAMZA_RE.sub(r"\1إِ", s)

    if keep_diacritics:
        s = ALL_DIAC_RE.sub(lambda m: m.group(0) if m.group(0) in STD_DIAC_SET else "", s)
        s = NON_ARABIC_DIAC_RE.sub(" ", s)
        s = ORPHAN_DIAC_RE.sub(r"\1", s)
        s = DIAC_CLUSTER_RE.sub(_normalize_diac_cluster, s)
    else:
        s = ALL_DIAC_RE.sub("", s)
        s = NON_ARABIC_PLAIN_RE.sub(" ", s)
        if unify_letters:
            s = s.translate(LOOKUP_LETTERS_MAP)

    return MULTI_SPACE_RE.sub(" ", s).strip()


def strip_diacritics(text, fix_lost_hamza: bool = True) -> str:
    """Strip diacritics while preserving ى, أ/إ/آ, and ة for diacritizer input."""
    return clean_text(text, keep_diacritics=False, fix_lost_hamza=fix_lost_hamza, unify_letters=False)


def normalize_for_lookup(text) -> str:
    """Normalize Arabic text for diacritic-free lookup matching."""
    return clean_text(text, keep_diacritics=False, fix_lost_hamza=True, unify_letters=True)


normalize_ar = normalize_for_lookup


def normalize_series(s: pd.Series) -> pd.Series:
    """Apply lookup normalization across a pandas Series."""
    return s.astype(str).map(normalize_for_lookup).astype(str)


def check_normalization(df: pd.DataFrame, n: int = 2000) -> float:
    """Measure how closely normalize_ar() reproduces the dataset's shatr_1_clean column."""
    smp = df.sample(min(n, len(df)), random_state=0)
    mine = normalize_series(smp["shatr_1"])
    ref = smp["shatr_1_clean"].astype(str).str.strip()
    ok = mine == ref
    agreement = float(ok.mean())
    print(f"normalization agreement on shatr_1: {agreement:.2%} ({ok.sum()}/{len(ok)})")
    if (~ok).any():
        bad = pd.DataFrame({"raw": smp["shatr_1"], "mine": mine, "dataset_clean": ref})[~ok].head(5)
        print("sample mismatches (adjust normalize_ar or plug in Grounding.py):")
        print(bad.to_string())
    return agreement


def guide_map(df: pd.DataFrame) -> dict[int, str]:
    """Build an id -> Arabic name lookup dict from a guide table."""
    cols = list(df.columns)
    id_col = next((c for c in cols if c.lower().endswith("id")), cols[0])
    rest = [c for c in cols if c != id_col]
    name_col = next((c for c in rest if c.lower().endswith("_ar")), rest[-1])
    return {int(k): v for k, v in zip(df[id_col], df[name_col])}


def as_list(x) -> list:
    """Coerce scalar, stringified list, tuple, or ndarray values into a Python list."""
    if isinstance(x, str):
        try:
            x = ast.literal_eval(x)
        except Exception:
            return [x]
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, tuple):
        x = list(x)
    return x if isinstance(x, list) else [x]


def tam_label(is_tam: int) -> str:
    """Return human-readable Arabic label for full (tam) vs shortened meters."""
    return "تام" if int(is_tam) == 1 else "غير تام (مجزوء/مشطور/منهوك)"
