"""
Lookup A: low-memory hash-indexed exact and fuzzy text lookup over Ashaar_lookup.
"""

from typing import Optional

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

from normalization import normalize_ar, normalize_series


def _h1(text: str) -> int:
    return int(hash_pandas_object(pd.Series([text]), index=False).to_numpy()[0])


def _find(hs: np.ndarray, order: np.ndarray, q: int) -> np.ndarray:
    lo = np.searchsorted(hs, q, side="left")
    hi = np.searchsorted(hs, q, side="right")
    return order[lo:hi]


class LookupIndex:
    """Low-memory index (sorted uint64 hashes) over the 2.3M-bayt lookup table."""

    def __init__(
        self,
        df: pd.DataFrame,
        meter_map: dict[int, str],
        era_map: dict[int, str],
        theme_map: dict[int, str],
        exclude_bayts=None,
    ):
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
        self.meter_map = meter_map
        self.era_map = era_map
        self.theme_map = theme_map

        h = hash_pandas_object(keys, index=False).to_numpy()
        self._o_bayt = np.argsort(h, kind="stable")
        self._h_bayt = h[self._o_bayt]

        self.shatr_all = pd.concat([s1, s2], ignore_index=True)
        h2 = hash_pandas_object(self.shatr_all, index=False).to_numpy()
        self._o_shatr = np.argsort(h2, kind="stable")
        self._h_shatr = h2[self._o_shatr]
        self._lens = None

    def info(self, row: int) -> dict:
        """Return structured metadata for a matched row index."""
        r = self.df.iloc[int(row)]
        mid, eid, tid = int(r["poem_meter"]), int(r["era_id"]), int(r["theme_id"])
        return {
            "meter_id": mid,
            "meter_ar": self.meter_map.get(mid),
            "poet": r["poet_name"],
            "era_id": eid,
            "era": self.era_map.get(eid),
            "theme_id": tid,
            "theme": self.theme_map.get(tid),
            "shatr_1": r["shatr_1"],
            "shatr_2": r["shatr_2"],
        }

    def lookup_bayt(self, shatr1: str, shatr2: str) -> list[dict]:
        """Exact normalized match on both shatrs."""
        n1, n2 = normalize_ar(shatr1), normalize_ar(shatr2)
        if not n1 or not n2 or self.n == 0:
            return []
        key = n1 + " " + n2
        rows = [r for r in _find(self._h_bayt, self._o_bayt, _h1(key)) if self.keys.iloc[r] == key]
        return [self.info(r) for r in rows[:5]]

    def lookup_shatr(self, shatr: str) -> list[dict]:
        """Exact normalized match on a single shatr."""
        q = normalize_ar(shatr)
        if not q or self.n == 0:
            return []
        pos = [p for p in _find(self._h_shatr, self._o_shatr, _h1(q)) if self.shatr_all.iloc[p] == q]
        return [self.info(p % self.n) for p in pos[:5]]

    def fuzzy_shatr(self, shatr: str, cutoff: float = 88.0) -> Optional[dict]:
        """Approximate match to tolerate ASR errors (requires `rapidfuzz`)."""
        try:
            from rapidfuzz import fuzz, process
        except ImportError:
            print("rapidfuzz not installed -> fuzzy lookup skipped (pip install rapidfuzz)")
            return None

        q = normalize_ar(shatr)
        if not q or self.n == 0:
            return None

        if self._lens is None:
            self._lens = self.shatr_all.str.len().to_numpy()

        tol = max(3, int(0.12 * len(q)))
        idx = np.flatnonzero(np.abs(self._lens - len(q)) <= tol)
        if len(idx) == 0:
            return None

        res = process.extractOne(
            q,
            self.shatr_all.iloc[idx].tolist(),
            scorer=fuzz.ratio,
            score_cutoff=cutoff,
        )
        if res is None:
            return None

        _, score, p = res
        out = self.info(int(idx[p]) % self.n)
        out["score"] = float(score)
        return out


def make_no_leak_index(
    lookup_df: pd.DataFrame,
    meter_map: dict[int, str],
    era_map: dict[int, str],
    theme_map: dict[int, str],
    test_df: pd.DataFrame,
    s1_col: str = "shatr_1",
    s2_col: str = "shatr_2",
) -> LookupIndex:
    """Build a LookupIndex excluding evaluation bayts to prevent test leakage."""
    ex = (test_df[s1_col].astype(str) + " " + test_df[s2_col].astype(str)).tolist()
    return LookupIndex(lookup_df, meter_map, era_map, theme_map, exclude_bayts=ex)
