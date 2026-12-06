"""Bahr_Meter lookup stage (converted from Bahr_Meter_lookup.ipynb).

Run:  pip install datasets huggingface_hub pandas pyarrow rapidfuzz
      python Bahr_Meter_lookup.py
"""


# # Bahr_Meter — Lookup stage
# 
# This notebook covers everything **after ASR** up to **identifying the meter (bahr)** through lookups (diacritization, arudi writing and the LLM are separate stages):
# 
# | # | Step | Function |
# |---|---|---|
# | A | Is the bayt/shatr already in `lookup`? (exact text match, then fuzzy match to tolerate ASR errors) | `LookupIndex.lookup_bayt / lookup_shatr / fuzzy_shatr` |
# | B | Match the 0/1 sequence against `tafeelah` → meter + tam/majzoo | `classify_shatr` (status = `exact`) |
# | C | One broken foot (tafeela) → nearest meter + broken foot + broken word + suggestions | `classify_shatr` (status = `near_miss`) |
# | D | More than one meter fits → ask for another bayt and intersect, or declare the bayt broken | `merge_results` |
# 
# **Important:** every row in `tafeelah` is a **shatr** (half-verse), not a full bayt, so classification is done per shatr and the two shatrs are merged afterwards.


# ## 0) Install libraries (once)


# %pip install -q datasets huggingface_hub pandas pyarrow rapidfuzz   (run in the terminal as: pip install ...)


# ## 1) Load the data
# - The small tables are downloaded in full.
# - `lookup` is large (2.37M bayts) and is loaded in full by default (`LOOKUP_MAX_ROWS = None`). For a quick trial set a number such as `100_000` (first rows only, may not cover every meter).
# - If the file is already on your machine, put its path in `LOOKUP_LOCAL_PATH`.


import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import pandas as pd
from datasets import load_dataset

REPO_ID = "AmrMaarouf/Bahr_Meter"
LOOKUP_LOCAL_PATH = None        # e.g. r"C:\Users\PC\Downloads\nlp\Bahr_Meter\Final_Data\Ashaar_lookup.parquet"
LOOKUP_MAX_ROWS = None          # None = all 2.37M bayts (use e.g. 100_000 for a quick trial)

def load_cfg(name):
    return load_dataset(REPO_ID, name, split="train").to_pandas()

tafeelah_df      = load_cfg("tafeelah")
ardui_df         = load_cfg("ardui")
foot_bits_df     = load_cfg("foot_to_bits")
meters_guide_df  = load_cfg("meters_guide")
era_guide_df     = load_cfg("era_guide")
theme_guide_df   = load_cfg("theme_guide")

LOOKUP_COLS = ["poem_meter", "shatr_1", "shatr_2", "shatr_1_clean", "shatr_2_clean",
               "poet_name", "theme_id", "era_id"]
if LOOKUP_LOCAL_PATH:
    lookup_df = pd.read_parquet(LOOKUP_LOCAL_PATH)
elif LOOKUP_MAX_ROWS:
    ds = load_dataset(REPO_ID, "lookup", split="train", streaming=True).take(LOOKUP_MAX_ROWS)
    lookup_df = pd.DataFrame(list(ds))
else:
    lookup_df = load_cfg("lookup")
lookup_df = lookup_df[LOOKUP_COLS]
print({k: len(v) for k, v in dict(lookup=lookup_df, tafeelah=tafeelah_df, ardui=ardui_df).items()})


# ## 2) Normalization (Grounding.py) + guides
# The code below is copied from `Second_Phase/ASR/Grounding.py` in the repo (the same normalization used to build the `*_clean` columns); the lookup uses its `normalize_for_lookup`. The cell after it measures how well it reproduces the dataset's own `*_clean` columns.


import math
import re
import unicodedata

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
    "\u0671": "\u0627"   # (ٱ) -> (ا)
})

# Letter unification used ONLY for diacritic-free ASR/dataset lookup
LOOKUP_LETTERS_MAP = str.maketrans({
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0622": "\u0627",  # آ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
    "\u0649": "\u064A",  # ى -> ي
    "\u0629": "\u0647"   # ة -> ه
})


def _normalize_diac_cluster(match: re.Match) -> str:
    """Keep at most one shadda (always first) followed by the last vowel/sukun."""
    cluster = match.group(0)
    has_shadda = SHADDA in cluster
    vowels = [c for c in cluster if c != SHADDA]
    vowel = vowels[-1] if vowels else ""
    return (SHADDA if has_shadda else "") + vowel


def _is_missing(text):
    return text is None or (isinstance(text, float) and math.isnan(text))


def clean_text(text, keep_diacritics = True, fix_lost_hamza = True, unify_letters = False):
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

def strip_diacritics(text, fix_lost_hamza = True):
    """Strip diacritics while preserving ى, أ/إ/آ, and ة for diacritizer input."""
    return clean_text(text, keep_diacritics=False, fix_lost_hamza=fix_lost_hamza, unify_letters=False)

def normalize_for_lookup(text):
    return clean_text(text, keep_diacritics=False, fix_lost_hamza=True, unify_letters=True)


import re, ast, json
import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object


# ---------- 1) Arabic normalization = Grounding.normalize_for_lookup ----------
normalize_ar = normalize_for_lookup          # defined in the Grounding cell above

def normalize_series(s: pd.Series) -> pd.Series:
    return s.astype(str).map(normalize_for_lookup).astype(str)

def check_normalization(df: pd.DataFrame, n: int = 2000) -> None:
    """Does our normalize_ar() reproduce the dataset's own *_clean columns?"""
    smp = df.sample(min(n, len(df)), random_state=0)
    mine = normalize_series(smp["shatr_1"])
    ref = smp["shatr_1_clean"].astype(str).str.strip()
    ok = (mine == ref)
    print(f"normalization agreement on shatr_1: {ok.mean():.2%} ({ok.sum()}/{len(ok)})")
    if (~ok).any():
        bad = pd.DataFrame({"raw": smp["shatr_1"], "mine": mine, "dataset_clean": ref})[~ok].head(5)
        print("sample mismatches (adjust normalize_ar or plug in Grounding.py):")
        print(bad.to_string())



# ---------- 2) Guides: id -> Arabic name ----------
def guide_map(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    id_col = next((c for c in cols if c.lower().endswith("id")), cols[0])
    rest = [c for c in cols if c != id_col]
    name_col = next((c for c in rest if c.lower().endswith("_ar")), rest[-1])
    return {int(k): v for k, v in zip(df[id_col], df[name_col])}

def as_list(x):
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

def tam_label(is_tam) -> str:
    return "تام" if int(is_tam) == 1 else "غير تام (مجزوء/مشطور/منهوك)"


check_normalization(lookup_df)

meter_map = guide_map(meters_guide_df)
era_map   = guide_map(era_guide_df)
theme_map = guide_map(theme_guide_df)
print(meters_guide_df.columns.tolist(), era_guide_df.columns.tolist(), theme_guide_df.columns.tolist())
print(meter_map)


# ## 3) Lookup A — bayt/shatr text lookup in `lookup`
# The index stores sorted hashes (about 18 MB per index) instead of 2.3M strings, so it is light on RAM.
# `lookup_bayt` = match both shatrs, `lookup_shatr` = match a single shatr, `fuzzy_shatr` = approximate match (needs `rapidfuzz`) to tolerate ASR errors.


# ---------- 3) Lookup A: bayt / shatr text lookup in `lookup` ----------
def _h1(text: str) -> int:
    return int(hash_pandas_object(pd.Series([text]), index=False).to_numpy()[0])

def _find(hs, order, q):
    lo = np.searchsorted(hs, q, side="left")
    hi = np.searchsorted(hs, q, side="right")
    return order[lo:hi]

class LookupIndex:
    """Low-memory index (sorted uint64 hashes) over the 2.3M-bayt lookup table."""
    def __init__(self, df, meter_map, era_map, theme_map, exclude_bayts=None):
        df = df.reset_index(drop=True)
        s1 = normalize_series(df["shatr_1_clean"])
        s2 = normalize_series(df["shatr_2_clean"])
        keys = s1 + " " + s2
        if exclude_bayts is not None and len(exclude_bayts):
            ex = set(normalize_series(pd.Series(list(exclude_bayts))))
            keep = ~keys.isin(ex)
            print(f"[no-leak] removed {int((~keep).sum())} bayts that exist in the exclusion set")
            df, s1, s2, keys = (x[keep].reset_index(drop=True) for x in (df, s1, s2, keys))
        self.df, self.s1, self.s2, self.keys = df, s1, s2, keys
        self.n = len(df)
        self.meter_map, self.era_map, self.theme_map = meter_map, era_map, theme_map
        h = hash_pandas_object(keys, index=False).to_numpy()
        self._o_bayt = np.argsort(h, kind="stable"); self._h_bayt = h[self._o_bayt]
        self.shatr_all = pd.concat([s1, s2], ignore_index=True)
        h2 = hash_pandas_object(self.shatr_all, index=False).to_numpy()
        self._o_shatr = np.argsort(h2, kind="stable"); self._h_shatr = h2[self._o_shatr]
        self._lens = None

    def info(self, row: int) -> dict:
        r = self.df.iloc[int(row)]
        mid, eid, tid = int(r["poem_meter"]), int(r["era_id"]), int(r["theme_id"])
        return {"meter_id": mid, "meter_ar": self.meter_map.get(mid),
                "poet": r["poet_name"], "era_id": eid, "era": self.era_map.get(eid),
                "theme_id": tid, "theme": self.theme_map.get(tid),
                "shatr_1": r["shatr_1"], "shatr_2": r["shatr_2"]}

    def lookup_bayt(self, shatr1: str, shatr2: str):
        key = normalize_ar(shatr1) + " " + normalize_ar(shatr2)
        rows = [r for r in _find(self._h_bayt, self._o_bayt, _h1(key)) if self.keys.iloc[r] == key]
        return [self.info(r) for r in rows[:5]]

    def lookup_shatr(self, shatr: str):
        q = normalize_ar(shatr)
        pos = [p for p in _find(self._h_shatr, self._o_shatr, _h1(q)) if self.shatr_all.iloc[p] == q]
        return [self.info(p % self.n) for p in pos[:5]]

    def fuzzy_shatr(self, shatr: str, cutoff: float = 88.0):
        """Fuzzy match to tolerate ASR errors. Needs `rapidfuzz`."""
        try:
            from rapidfuzz import process, fuzz
        except ImportError:
            print("rapidfuzz not installed -> fuzzy lookup skipped (pip install rapidfuzz)")
            return None
        q = normalize_ar(shatr)
        if self._lens is None:
            self._lens = self.shatr_all.str.len().to_numpy()
        tol = max(3, int(0.12 * len(q)))
        idx = np.flatnonzero(np.abs(self._lens - len(q)) <= tol)
        res = process.extractOne(q, self.shatr_all.iloc[idx].tolist(),
                                 scorer=fuzz.ratio, score_cutoff=cutoff)
        if res is None:
            return None
        _, score, p = res
        out = self.info(int(idx[p]) % self.n)
        out["score"] = float(score)
        return out


# ## 4) Lookup B — `tafeelah`
# Turns every row into variants (meter + feet + tam/majzoo). If the same sequence fits several meters, all of them are returned.
# `n_inconsistent` must be 0; otherwise some foot in `tafeelah` is missing from `foot_to_bits` (or its bits do not add up to the row's sequence).


# ---------- 4) Lookup B: tafeelah (bit sequence -> meter / feet / tam) ----------
def edit_distance(a: str, b: str, cap: int = None):
    if cap is not None and abs(len(a) - len(b)) > cap:
        return None
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (ca != cb), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    d = prev[-1]
    return d if cap is None or d <= cap else None

def align(u: str, c: str):
    """Levenshtein alignment. Returns [(i_in_u | None, j_in_c | None), ...]."""
    m, n = len(u), len(c)
    D = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): D[i][0] = i
    for j in range(n + 1): D[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            D[i][j] = min(D[i-1][j-1] + (u[i-1] != c[j-1]), D[i-1][j] + 1, D[i][j-1] + 1)
    i, j, pairs = m, n, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i-1][j-1] + (u[i-1] != c[j-1]):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i-1][j] + 1:
            pairs.append((i - 1, None)); i -= 1      # extra bit in the user's sequence
        else:
            pairs.append((None, j - 1)); j -= 1      # bit missing from the user's sequence
    return pairs[::-1]

class TafeelahIndex:
    def __init__(self, tafeelah_df, foot_bits_df, meter_map):
        self.meter_map = meter_map
        self.foot2bits = {f: str(b) for f, b in zip(foot_bits_df["foot"], foot_bits_df["bits"])}
        self.bits2feet = {}
        for f, b in self.foot2bits.items():
            self.bits2feet.setdefault(b, []).append(f)
        self.by_seq, self.n_inconsistent = {}, 0
        for row in tafeelah_df.itertuples(index=False):
            seq = str(row.sequence)
            metas = as_list(row.meter_id)
            feet_all = as_list(row.feet)
            feet_all = [feet_all] if feet_all and isinstance(feet_all[0], str) else [as_list(x) for x in feet_all]
            nfs, tams = as_list(row.n_feet), as_list(row.is_tam)
            k = len(metas)
            if len(feet_all) == 1 and k > 1: feet_all = feet_all * k
            if len(nfs) == 1 and k > 1: nfs = nfs * k
            if len(tams) == 1 and k > 1: tams = tams * k
            for mid, feet, nf, tam in zip(metas, feet_all, nfs, tams):
                fb = [self.foot2bits.get(f) for f in feet]
                if any(b is None for b in fb) or "".join(fb) != seq:
                    self.n_inconsistent += 1
                v = {"meter_id": int(mid), "meter_ar": meter_map.get(int(mid)),
                     "feet": list(feet), "n_feet": int(nf), "is_tam": int(tam), "foot_bits": fb}
                lst = self.by_seq.setdefault(seq, [])
                if not any(x["meter_id"] == v["meter_id"] and x["feet"] == v["feet"] for x in lst):
                    lst.append(v)
        print(f"tafeelah: {len(self.by_seq)} unique sequences | "
              f"{self.n_inconsistent} variants whose feet bits do not rebuild the sequence")

    def exact(self, seq: str):
        return self.by_seq.get(seq, [])

    def explain_near(self, u: str, cseq: str, v: dict, word_spans=None):
        fb = v["foot_bits"]
        if any(b is None for b in fb):
            return None
        ends = np.cumsum([len(b) for b in fb]).tolist()
        foot_of = lambda j: next(k for k, e in enumerate(ends) if j < e)
        assigned, edits, last_f, last_ui = [], {}, 0, 0
        for ui, cj in align(u, cseq):
            f = foot_of(cj) if cj is not None else last_f
            last_f = f
            assigned.append((ui, cj, f))
            if ui is not None: last_ui = ui
            if ui is None or cj is None or u[ui] != cseq[cj]:
                edits.setdefault(f, []).append(ui if ui is not None else last_ui)
        broken = sorted(edits)
        res = {"meter_id": v["meter_id"], "meter_ar": v["meter_ar"], "is_tam": v["is_tam"],
               "expected_feet": v["feet"], "broken_feet": broken,
               "n_edits": sum(len(x) for x in edits.values())}
        if len(broken) == 1:
            f = broken[0]
            seg = "".join(u[ui] for ui, cj, ff in assigned if ff == f and ui is not None)
            sug = list(self.bits2feet.get(seg, []))
            if not sug:
                sug = [ft for ft, b in self.foot2bits.items() if edit_distance(seg, b, 1) is not None]
            res.update({"broken_foot_index": f, "expected_foot": v["feet"][f],
                        "user_segment_bits": seg, "suggested_feet": sug})
            if word_spans:
                pos = set(edits[f])
                res["broken_words"] = [w for w, s, e in word_spans if any(s <= p < e for p in pos)]
        return res

def word_spans_from_bits(word_bits):
    """[(word, bits), ...] -> [(word, start, end), ...] positions inside the full sequence."""
    spans, p = [], 0
    for w, b in word_bits:
        spans.append((w, p, p + len(b))); p += len(b)
    return spans

def classify_shatr(seq: str, tindex: TafeelahIndex, word_bits=None, max_edits: int = 3) -> dict:
    seq = re.sub(r"[^01]", "", str(seq))
    ex = tindex.exact(seq)
    if ex:
        return {"status": "exact", "sequence": seq, "variants": ex,
                "meter_ids": sorted({v["meter_id"] for v in ex})}
    spans = word_spans_from_bits(word_bits) if word_bits else None
    near = []
    for cseq, vs in tindex.by_seq.items():
        d = edit_distance(seq, cseq, cap=max_edits)
        if d is not None:
            near.append((d, cseq, vs))
    cands = []
    for d, cseq, vs in sorted(near, key=lambda x: x[0]):
        for v in vs:
            e = tindex.explain_near(seq, cseq, v, spans)
            if e and len(e["broken_feet"]) == 1:
                e["distance"] = d
                cands.append(e)
    if cands:
        best = min(c["distance"] for c in cands)
        cands = [c for c in cands if c["distance"] == best]
        return {"status": "near_miss", "sequence": seq, "candidates": cands,
                "meter_ids": sorted({c["meter_id"] for c in cands})}
    return {"status": "broken", "sequence": seq, "meter_ids": []}


# ## 5) Merging results (intersection)


# ---------- 5) Merge several shatrs / bayts: meter intersection ----------
def merge_results(results: list) -> dict:
    sets = [set(r["meter_ids"]) for r in results if r["meter_ids"]]
    if len(sets) < len(results) or not sets:
        return {"status": "broken", "meter_ids": [], "need_another_bayt": False, "parts": results}
    inter = set.intersection(*sets)
    if not inter:
        return {"status": "broken", "meter_ids": [], "need_another_bayt": False,
                "note": "meters of the parts do not intersect", "parts": results}
    status = "exact" if all(r["status"] == "exact" for r in results) else "near_miss"
    return {"status": status, "meter_ids": sorted(inter),
            "need_another_bayt": len(inter) > 1, "parts": results}


# ## 6) Full pipeline for one bayt
# Order: exact bayt → exact shatr → fuzzy → (if none) sequences are needed from the diacritization/arudi stage → `classify_shatr` per shatr → `merge_results`.
# The output dict is what goes to the LLM/schema step.


# ---------- 6) End-to-end for one bayt -> dict ready for the LLM / schema ----------
def analyze_bayt(shatr1, shatr2, lindex: LookupIndex, tindex: TafeelahIndex,
                 seq1=None, seq2=None, word_bits1=None, word_bits2=None, use_fuzzy=True) -> dict:
    out = {"asr_shatr_1": shatr1, "asr_shatr_2": shatr2, "notes": []}

    hit = lindex.lookup_bayt(shatr1, shatr2)
    if hit:
        return {**out, "status": "found_in_dataset", "match_type": "exact_bayt", "match": hit[0],
                "alternatives": hit[1:]}
    for s in (shatr1, shatr2):
        hit = lindex.lookup_shatr(s)
        if hit:
            return {**out, "status": "found_in_dataset", "match_type": "exact_shatr", "match": hit[0],
                    "alternatives": hit[1:]}
    if use_fuzzy:
        for s in (shatr1, shatr2):
            f = lindex.fuzzy_shatr(s)
            if f:
                return {**out, "status": "found_in_dataset", "match_type": "fuzzy_shatr",
                        "score": f["score"], "match": f,
                        "notes": ["fuzzy match: ASR may differ slightly from the dataset text"]}

    if seq1 is None and seq2 is None:
        return {**out, "status": "not_in_dataset_needs_sequences",
                "notes": ["not found in lookup; run diacritization -> arudi -> 0/1 sequence, then call again with seq1/seq2"]}

    parts = []
    for seq, wb in ((seq1, word_bits1), (seq2, word_bits2)):
        if seq:
            parts.append(classify_shatr(seq, tindex, wb))
    merged = merge_results(parts)
    meters = []
    for mid in merged["meter_ids"]:
        tams = set()
        for p in parts:
            for v in p.get("variants", []):
                if v["meter_id"] == mid: tams.add(v["is_tam"])
            for c in p.get("candidates", []):
                if c["meter_id"] == mid: tams.add(c["is_tam"])
        meters.append({"meter_id": mid, "meter_ar": tindex.meter_map.get(mid),
                       "tam": [tam_label(t) for t in sorted(tams)]})
    out.update({"status": merged["status"], "meters": meters,
                "need_another_bayt": merged["need_another_bayt"], "parts": parts})
    if merged["need_another_bayt"]:
        out["notes"].append("more than one meter fits: ask for another bayt and merge with merge_results()")
    return out


# ## 7) Build the indexes


lindex = LookupIndex(lookup_df, meter_map, era_map, theme_map)
tindex = TafeelahIndex(tafeelah_df, foot_bits_df, meter_map)


# ## 8) Quick tests


# (a) every sequence in tafeelah must come back as exact
bad = [s for s in tindex.by_seq if classify_shatr(s, tindex)["status"] != "exact"]
print("tafeelah round-trip failures:", len(bad))

# (b) coverage: what share of ardui patterns exist exactly in tafeelah?
cov = ardui_df["pattern"].astype(str).map(lambda p: bool(tindex.exact(p))).mean()
print(f"ardui patterns found exactly in tafeelah: {cov:.1%}")

# (c) a bayt taken from lookup must be found
r = lookup_df.iloc[0]
print(analyze_bayt(r["shatr_1"], r["shatr_2"], lindex, tindex, use_fuzzy=False)["match_type"])


# (d) one broken foot: flip one bit of a valid sequence and see where the system locates the break
seq = next(iter(tindex.by_seq))
for pos in range(len(seq)):            # flip one bit at a time until the sequence is no longer an exact match
    broken = seq[:pos] + ("0" if seq[pos] == "1" else "1") + seq[pos + 1:]
    res = classify_shatr(broken, tindex)
    if res["status"] == "near_miss":
        break
print("flipped bit at", pos, "->", res["status"])
for c in res.get("candidates", [])[:3]:
    print({k: c[k] for k in ("meter_ar", "broken_foot_index", "expected_foot", "user_segment_bits", "suggested_feet")})

# (e) shape of the output that goes to the LLM
out = analyze_bayt("unknown first shatr", "unknown second shatr", lindex, tindex,
                   seq1=ardui_df["pattern"].iloc[0], seq2=ardui_df["pattern"].iloc[0], use_fuzzy=False)
print(json.dumps({k: v for k, v in out.items() if k != "parts"}, ensure_ascii=False, indent=2))


# ## 9) No leakage (for testing on `ashaar_meter`)
# When evaluating on test data, remove the test bayts from the index; otherwise every bayt is found at 100%, which is fake:


def make_no_leak_index(test_df, s1_col="shatr_1", s2_col="shatr_2"):
    ex = (test_df[s1_col].astype(str) + " " + test_df[s2_col].astype(str)).tolist()
    return LookupIndex(lookup_df, meter_map, era_map, theme_map, exclude_bayts=ex)

# example (after loading ashaar_meter into test_df):
# lindex_clean = make_no_leak_index(test_df)
