"""
Lookup B: tafeelah binary-sequence index, near-miss edit alignment, and shatr classification.
"""

import re
from typing import Optional

import numpy as np
import pandas as pd

from normalization import as_list


def edit_distance(a: str, b: str, cap: Optional[int] = None) -> Optional[int]:
    """Compute Levenshtein edit distance, returning None early if it exceeds `cap`."""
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


def align(u: str, c: str) -> list[tuple[Optional[int], Optional[int]]]:
    """Levenshtein alignment returning [(i_in_u | None, j_in_c | None), ...]."""
    m, n = len(u), len(c)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = min(
                dp[i - 1][j - 1] + (u[i - 1] != c[j - 1]),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    i, j, pairs = m, n, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (u[i - 1] != c[j - 1]):
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1]


class TafeelahIndex:
    """Index mapping prosodic 0/1 sequences to meters, tafeelah feet, and tam status."""

    def __init__(self, tafeelah_df: pd.DataFrame, foot_bits_df: pd.DataFrame, meter_map: dict[int, str]):
        self.meter_map = meter_map
        self.foot2bits = {f: str(b) for f, b in zip(foot_bits_df["foot"], foot_bits_df["bits"])}
        self.bits2feet: dict[str, list[str]] = {}
        for f, b in self.foot2bits.items():
            self.bits2feet.setdefault(b, []).append(f)

        self.by_seq: dict[str, list[dict]] = {}
        self.n_inconsistent = 0

        for row in tafeelah_df.itertuples(index=False):
            seq = str(row.sequence)
            metas = as_list(row.meter_id)
            feet_all = as_list(row.feet)
            feet_all = (
                [feet_all]
                if feet_all and isinstance(feet_all[0], str)
                else [as_list(x) for x in feet_all]
            )
            nfs, tams = as_list(row.n_feet), as_list(row.is_tam)
            k = len(metas)
            if len(feet_all) == 1 and k > 1:
                feet_all = feet_all * k
            if len(nfs) == 1 and k > 1:
                nfs = nfs * k
            if len(tams) == 1 and k > 1:
                tams = tams * k

            for mid, feet, nf, tam in zip(metas, feet_all, nfs, tams):
                fb = [self.foot2bits.get(f) for f in feet]
                if any(b is None for b in fb) or "".join(fb) != seq:
                    self.n_inconsistent += 1
                v = {
                    "meter_id": int(mid),
                    "meter_ar": meter_map.get(int(mid)),
                    "feet": list(feet),
                    "n_feet": int(nf),
                    "is_tam": int(tam),
                    "foot_bits": fb,
                }
                lst = self.by_seq.setdefault(seq, [])
                if not any(x["meter_id"] == v["meter_id"] and x["feet"] == v["feet"] for x in lst):
                    lst.append(v)

        print(
            f"tafeelah: {len(self.by_seq)} unique sequences | "
            f"{self.n_inconsistent} variants whose feet bits do not rebuild the sequence"
        )

    def exact(self, seq: str) -> list[dict]:
        """Return exact meter/tafeelah variants matching `seq`."""
        return self.by_seq.get(seq, [])

    def explain_near(self, u: str, cseq: str, v: dict, word_spans=None) -> Optional[dict]:
        """Pinpoint which foot (and optional word) broke when comparing `u` to candidate `cseq`."""
        fb = v["foot_bits"]
        if any(b is None for b in fb) or "".join(fb) != cseq:
            return None

        ends = np.cumsum([len(b) for b in fb]).tolist()
        foot_of = lambda j: next(k for k, e in enumerate(ends) if j < e)

        assigned, edits, last_f, last_ui = [], {}, 0, 0
        for ui, cj in align(u, cseq):
            f = foot_of(cj) if cj is not None else last_f
            last_f = f
            assigned.append((ui, cj, f))
            if ui is not None:
                last_ui = ui
            if ui is None or cj is None or u[ui] != cseq[cj]:
                edits.setdefault(f, []).append(ui if ui is not None else last_ui)

        broken = sorted(edits)
        res = {
            "meter_id": v["meter_id"],
            "meter_ar": v["meter_ar"],
            "is_tam": v["is_tam"],
            "n_feet": v["n_feet"],
            "expected_feet": v["feet"],
            "broken_feet": broken,
            "broken_feet_count": len(broken),
            "n_edits": sum(len(x) for x in edits.values()),
        }
        if len(broken) == 1:
            f = broken[0]
            seg = "".join(u[ui] for ui, cj, ff in assigned if ff == f and ui is not None)
            sug = list(self.bits2feet.get(seg, []))
            if not sug:
                sug = [ft for ft, b in self.foot2bits.items() if edit_distance(seg, b, 1) is not None]
            res.update({
                "broken_foot_index": f,
                "expected_foot": v["feet"][f],
                "expected_foot_bits": fb[f],
                "user_segment_bits": seg,
                "suggested_feet": sug,
                "suggested_feet_with_bits": [
                    {"foot": ft, "bits": self.foot2bits[ft]}
                    for ft in sug
                    if ft in self.foot2bits
                ],
            })
            if word_spans:
                pos = set(edits[f])
                res["broken_words"] = [w for w, s, e in word_spans if any(s <= p < e for p in pos)]
        return res


def word_spans_from_bits(word_bits: list[tuple[str, str]]) -> list[tuple[str, int, int]]:
    """Convert [(word, bits), ...] into [(word, start, end), ...] bit offsets."""
    spans, p = [], 0
    for w, b in word_bits:
        spans.append((w, p, p + len(b)))
        p += len(b)
    return spans


def classify_shatr(
    seq: str,
    tindex: TafeelahIndex,
    word_bits: Optional[list[tuple[str, str]]] = None,
    max_edits: int = 3,
) -> dict:
    """Classify one shatr's 0/1 prosodic sequence as exact, near_miss, or broken."""
    seq = re.sub(r"[^01]", "", str(seq))
    if not seq:
        return {
            "status": "broken",
            "sequence": "",
            "meter_ids": [],
            "belongs_to_meter": False,
            "break_reason": "empty_sequence",
            "note": "التقطيع فارغ ولا ينتمي لأي بحر",
        }

    ex = tindex.exact(seq)
    if ex:
        return {
            "status": "exact",
            "sequence": seq,
            "variants": ex,
            "meter_ids": sorted({v["meter_id"] for v in ex}),
            "belongs_to_meter": True,
            "broken_feet_count": 0,
        }

    spans = word_spans_from_bits(word_bits) if word_bits else None
    near = []
    for cseq, vs in tindex.by_seq.items():
        d = edit_distance(seq, cseq, cap=max_edits)
        if d is not None:
            near.append((d, cseq, vs))

    single_foot_cands = []
    multi_foot_counts = []
    for d, cseq, vs in sorted(near, key=lambda x: x[0]):
        for v in vs:
            e = tindex.explain_near(seq, cseq, v, spans)
            if not e:
                continue
            if len(e["broken_feet"]) == 1:
                e["distance"] = d
                single_foot_cands.append(e)
            elif len(e["broken_feet"]) > 1:
                multi_foot_counts.append(len(e["broken_feet"]))

    if single_foot_cands:
        best = min(c["distance"] for c in single_foot_cands)
        cands = [c for c in single_foot_cands if c["distance"] == best]
        return {
            "status": "near_miss",
            "sequence": seq,
            "candidates": cands,
            "meter_ids": sorted({c["meter_id"] for c in cands}),
            "belongs_to_meter": True,
            "broken_feet_count": 1,
        }

    if multi_foot_counts:
        min_broken = min(multi_foot_counts)
        return {
            "status": "broken",
            "sequence": seq,
            "meter_ids": [],
            "belongs_to_meter": False,
            "broken_feet_count": min_broken,
            "break_reason": "multi_tafeelah",
            "note": "الشطر مكسور في أكثر من تفعيلة ولا يتبع أي بحر من البحور الستة عشر",
        }

    return {
        "status": "broken",
        "sequence": seq,
        "meter_ids": [],
        "belongs_to_meter": False,
        "broken_feet_count": None,
        "break_reason": "no_matching_meter",
        "note": "الوزن بعيد عن جميع البحور الستة عشر ولا يتبع أي بحر",
    }
