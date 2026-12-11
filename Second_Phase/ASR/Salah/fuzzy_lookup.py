"""
fuzzy_lookup.py  --  "is this verse in the lookup dataset, even if ASR made mistakes?"


    pip install rapidfuzz pandas pyarrow

Input : the ASR text of one or two shatrs (no diacritics needed).
Output: dict(found, decision, score, second_score, n_matches, meters, meter_unique, rows)
    decision = "confident"  score >= ACCEPT_SCORE   (safe to use the meter)
               "possible"   score >= POSSIBLE_SCORE (show it, but do not trust it alone)
               "none"       nothing close enough
    found    = decision == "confident"

Both thresholds are first guesses. fuzzy_test.py prints the real scores so you can tune them.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

# ---------------------------------------------------------------- settings
_HERE = os.path.dirname(os.path.abspath(__file__))
_ASR_DIR = os.path.dirname(_HERE)
_REPO_ROOT = os.path.dirname(os.path.dirname(_ASR_DIR))
_REPO_PARQUET = os.path.join(_REPO_ROOT, "Final_Data", "Ashaar_lookup.parquet")
_LEGACY_PARQUET = r"D:\NLP Project\Ashaar_lookup.parquet"

GROUNDING_DIR = _ASR_DIR if os.path.exists(os.path.join(_ASR_DIR, "Grounding.py")) else _HERE
PARQUET_PATH = (
    os.environ.get("BAHR_LOOKUP_PARQUET")
    or (_REPO_PARQUET if os.path.exists(_REPO_PARQUET) else _LEGACY_PARQUET)
)
for _p in (_HERE, GROUNDING_DIR):
    if _p not in sys.path:
        sys.path.append(_p)
ACCEPT_SCORE = 75    # If the best match scores >= 75, decision is "confident" and found is True
"""
The pipeline trusts the match as a real hit—it returns meters and meter_unique, 
skips the LLM, and uses the clean stored verse from the dataset.

Why 75?
 - The highest score of any wrong verse in all tests was 65.
 - The lowest score of a correct verse was 79.
 - 75 sits safely in the gap between 65 and 79.
"""

POSSIBLE_SCORE = 70  # If the best match scores 70 to 74, decision is "possible" and found is False.
"""
It is not trusted as a hit 
(meters stays empty and pipeline.py treats it as a miss), 
but pipeline.py adds "lookup_possible" to flags so 
you know there was a near-miss worth inspecting.
"""

CUTOFF = 60         # Any verse in the dataset that scores below 60 is immediately treated as 0 and ignored.
                    # (makes the search faster)
"""
It saves time and memory so fuzzy_lookup.py doesn't waste effort sorting weak matches. 
Any score below 70 results in decision = "none" and found = False.
"""

from Grounding import normalize_for_lookup


NEEDED = ["poem_meter", "shatr_1", "shatr_2", "shatr_1_clean", "shatr_2_clean",
          "poet_name", "theme_id", "era_id"]
INFO = ["poem_meter", "poet_name", "theme_id", "era_id"]


class FuzzyLookup:
    def __init__(self, df):
        self.df = df[NEEDED].reset_index(drop=True)
        # Keeps only the 8 columns listed in NEEDED (ignoring any extra columns in df).
        a = self.df["shatr_1_clean"].fillna("").tolist()
        b = self.df["shatr_2_clean"].fillna("").tolist()
        """
        Pulls the two pre-cleaned (diacritic-free) shatr columns into plain Python lists a and b.
        .fillna("") replaces any missing (NaN) cells with "" so string joining and rapidfuzz never crash on missing data.
        .tolist() converts them from pandas Series to regular Python lists, which rapidfuzz can scan much faster.
        """
        self._whole = [x + " " + y for x, y in zip(a, b)]   # the whole verse, both shatrs
        self._a, self._b = a, b                             # used only when one shatr is given

    def _top(self, query, choices, k=10):
        """Scores of `query` against every choice. Returns [(row, score)] best first."""
        s = process.cdist([query], choices, scorer=fuzz.ratio,
                          score_cutoff=CUTOFF, workers=-1, dtype=np.uint8)[0]
        """
        - process.cdist compares [query] (a 1-item list) against every verse in choices and returns a 2D score table;
         [0] grabs the first (and only) row, giving a 1D NumPy array s of scores.
        - scorer=fuzz.ratio: measures character-level similarity (0 to 100). 
        - score_cutoff=CUTOFF: any verse scoring below 60 is immediately set to 0.  
        - workers=-1: uses all CPU cores in parallel to run the comparisons faster.  
        - dtype=np.uint8: stores each score as a tiny 1-byte unsigned integer (0–255) to save memory.
        """
        k = min(k, len(s))  # k: how many top matches to keep and return
                            # if choices has fewer than k (10) verses, shrink k so the next step doesn't crash.
        idx = np.argpartition(-s.astype(np.int16), k - 1)[:k] # Instead of sorting the entire dataset (slow),
                                                              # np.argpartition finds the indices of the top k scores much faster.
        idx = idx[np.argsort(-s[idx].astype(np.int16), kind="stable")] # Sorts only those k (10) winners from highest score to lowest.
        return [(int(i), int(s[i])) for i in idx if s[i] > 0]

    def find(self, shatr, second=None, max_rows=5):
        k1 = normalize_for_lookup(shatr)
        k2 = normalize_for_lookup(second) if second is not None else ""
        if not k1:
            return self._result([])
        if k2:
            # ASR may swap nothing, but the verse is always shatr_1 then shatr_2
            hits = self._top(k1 + " " + k2, self._whole)
        else:
            hits = self._top(k1, self._a) + self._top(k1, self._b)
            hits.sort(key=lambda t: -t[1])
        return self._result(hits, max_rows)

    def find_verse(self, text, max_rows=5):
        """
        Whole verse as ONE string (both shatrs, any split). Compared with max_rows of dataset verses.
        here k is just a local variable name for the cleaned query string—unrelated to k=10 in _top
        """

        k = normalize_for_lookup(text) # Cleans text using Grounding.normalize_for_lookup
        if not k:
            return self._result([])
        """
        if k is empty (for example, text was blank or had no Arabic letters), 
        skip the search and immediately return a clean "none" result dictionary.
        """
        return self._result(self._top(k, self._whole), max_rows)

    def _result(self, hits, max_rows=5):
        out = {"found": False, "decision": "none", "score": 0, "second_score": 0,
               "n_matches": 0, "meters": [], "meter_unique": False, "rows": []}
        if not hits:
            return out
        best = hits[0][1]
        top = [r for r, s in hits if s >= best - 1]           # the same verse in several poems
        # second_score = best score among rows that are NOT the same verse text
        best_text = self._whole[hits[0][0]]
        others = [s for r, s in hits if self._whole[r] != best_text]
        out["score"] = best
        out["second_score"] = others[0] if others else 0
        out["decision"] = ("confident" if best >= ACCEPT_SCORE
                           else "possible" if best >= POSSIBLE_SCORE else "none")
        out["found"] = out["decision"] == "confident"
        sub = self.df.iloc[top]
        out["n_matches"] = len(top)
        # meters are only reported for a confident match, so nobody uses the meter of a weak guess
        if out["found"]:
            out["meters"] = sorted(set(sub["poem_meter"].tolist()))
            out["meter_unique"] = len(out["meters"]) == 1
        out["rows"] = sub.head(max_rows)[["shatr_1", "shatr_2"] + INFO].to_dict("records")
        return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print("loading data ...")
    data = pd.read_parquet(PARQUET_PATH, columns=NEEDED)
    t0 = time.perf_counter()
    lk = FuzzyLookup(data)
    print(f"index built in {time.perf_counter() - t0:.1f} s ({len(data)} verses)")
    row = data.iloc[1]
    t = time.perf_counter()
    res = lk.find(row["shatr_1"], row["shatr_2"])
    print(f"one lookup: {1000 * (time.perf_counter() - t):.0f} ms")
    print({k: v for k, v in res.items() if k != "rows"})