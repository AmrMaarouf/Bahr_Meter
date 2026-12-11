"""
End-to-end Bahr_Meter lookup pipeline, multi-bayt merger, and Docker/CLI entrypoint.

Covers: exact bayt -> exact shatr -> fuzzy shatr -> 0/1 sequence classification
via TafeelahIndex -> multi-shatr / multi-bayt meter intersection -> optional
Gemini LLM Arabic explanation & word-replacement stage -> TTS-ready JSON.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from data_loader import REPO_ID, LookupDataBundle, load_all_tables
from llm_analyzer import analyze_with_llm
from lookup_index import LookupIndex
from normalization import check_normalization, guide_map, normalize_ar, tam_label
from tafeelah_index import TafeelahIndex, classify_shatr


def _counterpart_matches(shatr_text: str, candidate_text: str, cutoff: float = 75.0) -> bool:
    """Check whether a non-empty counterpart shatr plausibly matches the dataset row."""
    a, b = normalize_ar(shatr_text), normalize_ar(candidate_text)
    if not a:
        return True
    if a == b:
        return True
    try:
        from rapidfuzz import fuzz

        return fuzz.ratio(a, b) >= cutoff
    except ImportError:
        return False


def _broken_tafeelah_count(part: dict) -> int:
    if part.get("status") == "exact":
        return 0
    if part.get("status") == "near_miss":
        return 1
    cnt = part.get("broken_feet_count")
    return int(cnt) if cnt is not None else 2


def merge_results(results: list[dict], max_broken_tafeelahs: int = 1) -> dict:
    """Intersect candidate meter IDs across multiple shatrs or bayts."""
    if not results:
        return {
            "status": "broken",
            "meter_ids": [],
            "belongs_to_meter": False,
            "need_another_bayt": False,
            "break_scope": "no_matching_meter",
            "note": "لا توجد مدخلات كافية لتحديد البحر",
            "parts": results,
        }

    if any(r.get("status") == "broken" or not r.get("meter_ids") for r in results):
        multi = any(
            r.get("break_scope") == "multi_tafeelah" or r.get("break_reason") == "multi_tafeelah"
            for r in results
        )
        scope = "multi_tafeelah" if multi else "no_matching_meter"
        note = (
            "مكسور في أكثر من تفعيلة ولا يتبع أي بحر من البحور الستة عشر"
            if multi
            else "البيت مكسور ولا يتبع أي بحر من البحور الستة عشر"
        )
        return {
            "status": "broken",
            "meter_ids": [],
            "belongs_to_meter": False,
            "need_another_bayt": False,
            "break_scope": scope,
            "note": note,
            "parts": results,
        }

    total_broken = sum(_broken_tafeelah_count(r) for r in results)
    if total_broken > max_broken_tafeelahs:
        return {
            "status": "broken",
            "meter_ids": [],
            "belongs_to_meter": False,
            "need_another_bayt": False,
            "break_scope": "multi_tafeelah",
            "note": "البيت مكسور في أكثر من تفعيلة ولا يتبع أي بحر من البحور الستة عشر",
            "parts": results,
        }

    sets = [set(r["meter_ids"]) for r in results]
    inter = set.intersection(*sets)
    if not inter:
        return {
            "status": "broken",
            "meter_ids": [],
            "belongs_to_meter": False,
            "need_another_bayt": False,
            "break_scope": "meter_mismatch",
            "note": "لم تتطابق الأجزاء على بحر مشترك (لا يتبع أي بحر)",
            "parts": results,
        }

    status = "exact" if all(r.get("status") == "exact" for r in results) else "near_miss"
    return {
        "status": status,
        "meter_ids": sorted(inter),
        "belongs_to_meter": True,
        "need_another_bayt": len(inter) > 1,
        "break_scope": "single_tafeelah" if status == "near_miss" else None,
        "parts": results,
    }


def _try_shatr_to_sequence(shatr: str) -> Optional[str]:
    """Compute binary 0/1 scansion via pure-Python Layla arudi/sequence when available."""
    if not shatr or not str(shatr).strip():
        return None
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from Second_Phase.Layla.sequence import shatr_to_sequence

        seq = shatr_to_sequence(shatr)
        return seq or None
    except Exception:
        return None


def _extract_dataset_tafeelah(
    tindex: TafeelahIndex,
    meter_id: int,
    match_row: dict,
    seq1: Optional[str] = None,
    seq2: Optional[str] = None,
) -> dict:
    """Resolve the matching tafeelah pattern from Ashaar_tafeelah_clean for a dataset hit."""
    s1 = seq1 or _try_shatr_to_sequence(match_row.get("shatr_1", ""))
    s2 = seq2 or _try_shatr_to_sequence(match_row.get("shatr_2", ""))

    def _exact_feet(seq: Optional[str]) -> Optional[list[str]]:
        if not seq:
            return None
        for v in tindex.exact(seq):
            if v["meter_id"] == meter_id:
                return list(v["feet"])
        return None

    f1 = _exact_feet(s1)
    f2 = _exact_feet(s2)
    source = "tafeelah_dataset_exact"
    if not f1 or not f2:
        canon = tindex.feet_for_meter(meter_id)
        canon_feet = list(canon[0]["feet"]) if canon else []
        if not f1 and not f2:
            source = "tafeelah_dataset_canonical"
        elif not f1 or not f2:
            source = "tafeelah_dataset_partial_exact"
        f1 = f1 or canon_feet
        f2 = f2 or canon_feet

    return {
        "meter_id": int(meter_id),
        "meter_ar": tindex.meter_map.get(int(meter_id)),
        "shatr_1_feet": f1,
        "shatr_2_feet": f2,
        "feet": f1 or f2,
        "source": source,
    }


def _extract_scansion_tafeelah(
    parts: list[dict],
    shatrs_meta: list[tuple[int, str]],
    meter_ids: list[int],
    tindex: TafeelahIndex,
) -> Optional[dict]:
    """Build tafeelah summary directly from scansion matches in TafeelahIndex."""
    if not meter_ids:
        return None
    by_meter = []
    for mid in meter_ids:
        s1_feet: list[str] = []
        s2_feet: list[str] = []
        for part, (shatr_idx, _) in zip(parts, shatrs_meta):
            feet: list[str] = []
            for v in part.get("variants", []):
                if v["meter_id"] == mid:
                    feet = list(v["feet"])
                    break
            if not feet:
                for c in part.get("candidates", []):
                    if c["meter_id"] == mid:
                        feet = list(c["expected_feet"])
                        break
            if shatr_idx == 1 and not s1_feet:
                s1_feet = feet
            elif shatr_idx == 2 and not s2_feet:
                s2_feet = feet
        by_meter.append({
            "meter_id": int(mid),
            "meter_ar": tindex.meter_map.get(int(mid)),
            "shatr_1_feet": s1_feet,
            "shatr_2_feet": s2_feet,
        })
    primary = by_meter[0]
    return {
        "meter_id": primary["meter_id"],
        "meter_ar": primary["meter_ar"],
        "shatr_1_feet": primary["shatr_1_feet"],
        "shatr_2_feet": primary["shatr_2_feet"],
        "feet": primary["shatr_1_feet"] or primary["shatr_2_feet"],
        "by_meter": by_meter,
        "source": "tafeelah_dataset_exact",
    }


def _collect_broken_details(
    parts: list[dict],
    shatrs: list[tuple[int, str]],
    meter_ids: list[int],
) -> list[dict]:
    """Summarize single-tafeelah break candidates matching the surviving meter_ids."""
    allowed = set(meter_ids)
    details = []
    for part, (shatr_idx, shatr_text) in zip(parts, shatrs):
        if part.get("status") != "near_miss":
            continue
        for c in part.get("candidates", []):
            if allowed and c["meter_id"] not in allowed:
                continue
            details.append({
                "shatr_index": shatr_idx,
                "shatr_text": shatr_text,
                "meter_id": c["meter_id"],
                "meter_ar": c["meter_ar"],
                "is_tam": c["is_tam"],
                "expected_feet": c["expected_feet"],
                "broken_foot_index": c["broken_foot_index"],
                "broken_foot_index_1based": c["broken_foot_index"] + 1,
                "expected_foot": c["expected_foot"],
                "expected_foot_bits": c.get("expected_foot_bits"),
                "prev_foot": c.get("prev_foot"),
                "next_foot": c.get("next_foot"),
                "user_segment_bits": c["user_segment_bits"],
                "suggested_feet": c.get("suggested_feet", []),
                "suggested_feet_with_bits": c.get("suggested_feet_with_bits", []),
                "broken_words": c.get("broken_words", []),
                "broken_word_details": c.get("broken_word_details", []),
                "spills_across_feet": c.get("spills_across_feet", False),
                "distance": c.get("distance"),
            })
    return details


def analyze_bayt(
    shatr1: str,
    shatr2: str,
    lindex: LookupIndex,
    tindex: TafeelahIndex,
    seq1: Optional[str] = None,
    seq2: Optional[str] = None,
    word_bits1=None,
    word_bits2=None,
    use_fuzzy: bool = True,
    use_lookup: bool = True,
) -> dict:
    """Analyze one bayt using dataset lookup first, falling back to 0/1 scansion sequences."""
    out = {"asr_shatr_1": shatr1, "asr_shatr_2": shatr2, "notes": []}

    if use_lookup:
        hit = lindex.lookup_bayt(shatr1, shatr2)
        if hit:
            mid = hit[0]["meter_id"]
            return {
                **out,
                "status": "found_in_dataset",
                "match_type": "exact_bayt",
                "is_broken": False,
                "belongs_to_meter": True,
                "meter_ids": [mid],
                "tafeelah": _extract_dataset_tafeelah(tindex, mid, hit[0], seq1=seq1, seq2=seq2),
                "match": hit[0],
                "alternatives": hit[1:],
            }

        for idx, (s, other, other_key) in enumerate(
            ((shatr1, shatr2, "shatr_2"), (shatr2, shatr1, "shatr_1")), start=1
        ):
            hit = lindex.lookup_shatr(s)
            if hit:
                # If sequences were provided and the other shatr is clearly different from the
                # dataset's counterpart shatr, verify via scansion instead of trusting one half.
                if (seq1 or seq2) and not _counterpart_matches(other, hit[0][other_key]):
                    continue
                mid = hit[0]["meter_id"]
                return {
                    **out,
                    "status": "found_in_dataset",
                    "match_type": "exact_shatr",
                    "matched_shatr": idx,
                    "is_broken": False,
                    "belongs_to_meter": True,
                    "meter_ids": [mid],
                    "tafeelah": _extract_dataset_tafeelah(tindex, mid, hit[0], seq1=seq1, seq2=seq2),
                    "match": hit[0],
                    "alternatives": hit[1:],
                }

        if use_fuzzy:
            for idx, (s, other, other_key) in enumerate(
                ((shatr1, shatr2, "shatr_2"), (shatr2, shatr1, "shatr_1")), start=1
            ):
                f = lindex.fuzzy_shatr(s)
                if f:
                    if (seq1 or seq2) and not _counterpart_matches(other, f[other_key]):
                        continue
                    mid = f["meter_id"]
                    return {
                        **out,
                        "status": "found_in_dataset",
                        "match_type": "fuzzy_shatr",
                        "matched_shatr": idx,
                        "score": f["score"],
                        "is_broken": False,
                        "belongs_to_meter": True,
                        "meter_ids": [mid],
                        "tafeelah": _extract_dataset_tafeelah(tindex, mid, f, seq1=seq1, seq2=seq2),
                        "match": f,
                        "notes": ["fuzzy match: ASR may differ slightly from the dataset text"],
                    }

    if seq1 is None and seq2 is None:
        return {
            **out,
            "status": "not_in_dataset_needs_sequences",
            "is_broken": False,
            "belongs_to_meter": None,
            "meter_ids": [],
            "notes": [
                "not found in lookup; run diacritization -> arudi -> 0/1 sequence, "
                "then call again with seq1/seq2"
            ],
        }

    active_inputs = [
        (idx, txt, seq, wb)
        for idx, txt, seq, wb in (
            (1, shatr1, seq1, word_bits1),
            (2, shatr2, seq2, word_bits2),
        )
        if seq is not None and str(seq).strip() != ""
    ]
    parts = [classify_shatr(seq, tindex, wb) for _, _, seq, wb in active_inputs]
    shatrs_meta = [(idx, txt) for idx, txt, _, _ in active_inputs]
    merged = merge_results(parts)

    meters = []
    for mid in merged["meter_ids"]:
        tams = set()
        for p in parts:
            for v in p.get("variants", []):
                if v["meter_id"] == mid:
                    tams.add(v["is_tam"])
            for c in p.get("candidates", []):
                if c["meter_id"] == mid:
                    tams.add(c["is_tam"])
        meters.append({
            "meter_id": mid,
            "meter_ar": tindex.meter_map.get(mid),
            "tam": [tam_label(t) for t in sorted(tams)],
        })

    is_broken = merged["status"] in ("near_miss", "broken")
    broken_details = (
        _collect_broken_details(parts, shatrs_meta, merged["meter_ids"])
        if merged["status"] == "near_miss"
        else []
    )
    tafeelah = (
        _extract_scansion_tafeelah(parts, shatrs_meta, merged["meter_ids"], tindex)
        if merged["status"] in ("exact", "near_miss")
        else None
    )
    out.update({
        "status": merged["status"],
        "is_broken": is_broken,
        "belongs_to_meter": merged["belongs_to_meter"],
        "meter_ids": merged["meter_ids"],
        "meters": meters,
        "tafeelah": tafeelah,
        "need_another_bayt": merged["need_another_bayt"],
        "break_scope": merged.get("break_scope"),
        "broken_reason": merged.get("note"),
        "broken_details": broken_details,
        "parts": parts,
    })
    if merged.get("note"):
        out["notes"].append(merged["note"])
    if merged["need_another_bayt"]:
        out["notes"].append("more than one meter fits: ask for another bayt and merge with merge_results()")
    return out


def analyze_bayts(
    bayts: list[dict],
    lindex: LookupIndex,
    tindex: TafeelahIndex,
    use_fuzzy: bool = True,
    use_lookup: bool = True,
) -> dict:
    """Analyze multiple bayts together and confirm a single shared meter or report broken."""
    if not bayts:
        return {
            "status": "broken",
            "is_broken": True,
            "belongs_to_meter": False,
            "meter_ids": [],
            "meters": [],
            "break_scope": "no_matching_meter",
            "broken_reason": "لم يتم تمرير أي أبيات للتحليل",
            "bayts": [],
        }

    results = [
        analyze_bayt(
            shatr1=b.get("shatr_1", ""),
            shatr2=b.get("shatr_2", ""),
            lindex=lindex,
            tindex=tindex,
            seq1=b.get("seq_1"),
            seq2=b.get("seq_2"),
            word_bits1=b.get("word_bits_1"),
            word_bits2=b.get("word_bits_2"),
            use_fuzzy=use_fuzzy,
            use_lookup=use_lookup,
        )
        for b in bayts
    ]
    if len(results) == 1:
        return results[0]

    shatr_1_all = "\n".join(r.get("asr_shatr_1", "") for r in results if r.get("asr_shatr_1"))
    shatr_2_all = "\n".join(r.get("asr_shatr_2", "") for r in results if r.get("asr_shatr_2"))

    broken_bayts = [r for r in results if r.get("is_broken")]
    if len(broken_bayts) > 1 or any(r.get("status") == "broken" for r in results):
        return {
            "asr_shatr_1": shatr_1_all,
            "asr_shatr_2": shatr_2_all,
            "status": "broken",
            "is_broken": True,
            "belongs_to_meter": False,
            "meter_ids": [],
            "meters": [],
            "need_another_bayt": False,
            "break_scope": "multi_bayt",
            "broken_reason": "مكسور في أكثر من بيت أو لا يتبع أي بحر من البحور الستة عشر",
            "notes": ["مكسور في أكثر من بيت أو لا يتبع أي بحر من البحور الستة عشر"],
            "bayts": results,
        }

    if any(r.get("status") == "not_in_dataset_needs_sequences" for r in results):
        return {
            "asr_shatr_1": shatr_1_all,
            "asr_shatr_2": shatr_2_all,
            "status": "not_in_dataset_needs_sequences",
            "is_broken": False,
            "belongs_to_meter": None,
            "meter_ids": [],
            "meters": [],
            "notes": ["بعض الأبيات غير موجود في قاعدة البيانات ويحتاج تقطيعاً عروضياً"],
            "bayts": results,
        }

    sets = [set(r["meter_ids"]) for r in results if r.get("meter_ids")]
    inter = set.intersection(*sets) if len(sets) == len(results) and sets else set()
    if not inter:
        return {
            "asr_shatr_1": shatr_1_all,
            "asr_shatr_2": shatr_2_all,
            "status": "broken",
            "is_broken": True,
            "belongs_to_meter": False,
            "meter_ids": [],
            "meters": [],
            "need_another_bayt": False,
            "break_scope": "meter_mismatch",
            "broken_reason": "الأبيات لا تنتمي إلى بحر واحد مشترك",
            "notes": ["الأبيات لا تنتمي إلى بحر واحد مشترك"],
            "bayts": results,
        }

    sorted_ids = sorted(inter)
    meters = [{"meter_id": mid, "meter_ar": tindex.meter_map.get(mid)} for mid in sorted_ids]
    is_broken = bool(broken_bayts)
    status = "near_miss" if is_broken else ("found_in_dataset" if all(r["status"] == "found_in_dataset" for r in results) else "exact")
    broken_details = [d for r in broken_bayts for d in r.get("broken_details", []) if d["meter_id"] in inter]

    tafeelah = None
    if not is_broken:
        win_id = sorted_ids[0]
        for r in results:
            tf = r.get("tafeelah") or {}
            by_m = tf.get("by_meter") or []
            matched_bm = next((bm for bm in by_m if bm.get("meter_id") == win_id), None)
            if matched_bm:
                tafeelah = {
                    "meter_id": win_id,
                    "meter_ar": matched_bm.get("meter_ar") or tindex.meter_map.get(win_id),
                    "shatr_1_feet": matched_bm.get("shatr_1_feet", []),
                    "shatr_2_feet": matched_bm.get("shatr_2_feet", []),
                    "feet": matched_bm.get("shatr_1_feet") or matched_bm.get("shatr_2_feet") or [],
                    "by_meter": [bm for bm in by_m if bm.get("meter_id") in inter],
                    "source": tf.get("source", "tafeelah_dataset_exact"),
                }
                break
            if tf.get("meter_id") == win_id:
                tafeelah = tf
                break
        if not tafeelah:
            canon = tindex.feet_for_meter(win_id)
            if canon:
                tafeelah = {
                    "meter_id": win_id,
                    "meter_ar": tindex.meter_map.get(win_id),
                    "shatr_1_feet": list(canon[0]["feet"]),
                    "shatr_2_feet": list(canon[0]["feet"]),
                    "feet": list(canon[0]["feet"]),
                    "source": "tafeelah_dataset_canonical",
                }
    elif broken_details:
        tafeelah = {
            "meter_id": broken_details[0]["meter_id"],
            "meter_ar": broken_details[0]["meter_ar"],
            "expected_feet": broken_details[0]["expected_feet"],
            "feet": broken_details[0]["expected_feet"],
            "source": "tafeelah_dataset_near_miss",
        }

    return {
        "asr_shatr_1": shatr_1_all,
        "asr_shatr_2": shatr_2_all,
        "status": status,
        "is_broken": is_broken,
        "belongs_to_meter": True,
        "meter_ids": sorted_ids,
        "meters": meters,
        "tafeelah": tafeelah,
        "need_another_bayt": len(sorted_ids) > 1,
        "break_scope": "single_tafeelah" if is_broken else None,
        "broken_details": broken_details,
        "match": results[0].get("match") if status == "found_in_dataset" else None,
        "notes": [],
        "bayts": results,
    }


class LookupPipeline:
    """High-level wrapper holding loaded tables and both LookupIndex & TafeelahIndex."""

    def __init__(self, bundle: LookupDataBundle, exclude_bayts=None):
        self.bundle = bundle
        self.meter_map = guide_map(bundle.meters_guide_df)
        self.era_map = guide_map(bundle.era_guide_df)
        self.theme_map = guide_map(bundle.theme_guide_df)
        self.lindex = LookupIndex(
            bundle.lookup_df,
            self.meter_map,
            self.era_map,
            self.theme_map,
            exclude_bayts=exclude_bayts,
        )
        self.tindex = TafeelahIndex(bundle.tafeelah_df, bundle.foot_bits_df, self.meter_map)

    @classmethod
    def from_sources(
        cls,
        repo_id: str = REPO_ID,
        lookup_local_path: Optional[str | Path] = None,
        local_dir: Optional[str | Path] = None,
        max_rows: Optional[int] = None,
        exclude_bayts=None,
    ) -> "LookupPipeline":
        bundle = load_all_tables(
            repo_id=repo_id,
            lookup_local_path=lookup_local_path,
            local_dir=local_dir,
            max_rows=max_rows,
        )
        return cls(bundle, exclude_bayts=exclude_bayts)

    def analyze(
        self,
        shatr1: str,
        shatr2: str,
        seq1: Optional[str] = None,
        seq2: Optional[str] = None,
        word_bits1=None,
        word_bits2=None,
        use_fuzzy: bool = True,
        use_lookup: bool = True,
    ) -> dict:
        return analyze_bayt(
            shatr1=shatr1,
            shatr2=shatr2,
            lindex=self.lindex,
            tindex=self.tindex,
            seq1=seq1,
            seq2=seq2,
            word_bits1=word_bits1,
            word_bits2=word_bits2,
            use_fuzzy=use_fuzzy,
            use_lookup=use_lookup,
        )

    def analyze_poem(
        self,
        bayts: list[dict],
        use_fuzzy: bool = True,
        use_lookup: bool = True,
    ) -> dict:
        return analyze_bayts(
            bayts=bayts,
            lindex=self.lindex,
            tindex=self.tindex,
            use_fuzzy=use_fuzzy,
            use_lookup=use_lookup,
        )

    def analyze_with_llm(
        self,
        shatr1: str,
        shatr2: str,
        seq1: Optional[str] = None,
        seq2: Optional[str] = None,
        word_bits1=None,
        word_bits2=None,
        use_fuzzy: bool = True,
        use_lookup: bool = True,
        llm_client=None,
        use_llm: bool = True,
    ) -> dict:
        lookup_result = self.analyze(
            shatr1=shatr1,
            shatr2=shatr2,
            seq1=seq1,
            seq2=seq2,
            word_bits1=word_bits1,
            word_bits2=word_bits2,
            use_fuzzy=use_fuzzy,
            use_lookup=use_lookup,
        )
        llm_result = analyze_with_llm(lookup_result, client=llm_client, use_llm=use_llm)
        return {"lookup": lookup_result, "llm": llm_result}

    def analyze_poem_with_llm(
        self,
        bayts: list[dict],
        use_fuzzy: bool = True,
        use_lookup: bool = True,
        llm_client=None,
        use_llm: bool = True,
    ) -> dict:
        lookup_result = self.analyze_poem(bayts=bayts, use_fuzzy=use_fuzzy, use_lookup=use_lookup)
        llm_result = analyze_with_llm(lookup_result, client=llm_client, use_llm=use_llm)
        return {"lookup": lookup_result, "llm": llm_result}


def _run_demo(
    local_dir: Optional[str],
    lookup_local_path: Optional[str],
    max_rows: Optional[int],
    with_llm: bool = False,
) -> None:
    effective_rows = 1000 if max_rows is None and not lookup_local_path and not local_dir else max_rows
    pipe = LookupPipeline.from_sources(
        lookup_local_path=lookup_local_path,
        local_dir=local_dir,
        max_rows=effective_rows,
    )
    check_normalization(pipe.bundle.lookup_df)

    bad = [s for s in pipe.tindex.by_seq if classify_shatr(s, pipe.tindex)["status"] != "exact"]
    print("tafeelah round-trip failures:", len(bad))

    cov = pipe.bundle.ardui_df["pattern"].astype(str).map(lambda p: bool(pipe.tindex.exact(p))).mean()
    print(f"ardui patterns found exactly in tafeelah: {cov:.1%}")

    r = pipe.bundle.lookup_df.iloc[0]
    hit = pipe.analyze_with_llm(r["shatr_1"], r["shatr_2"], use_fuzzy=False, use_llm=with_llm)
    print("sample lookup match_type:", hit["lookup"]["match_type"])
    print("sample LLM reply:", hit["llm"]["reply_ar"])

    seq = next(iter(pipe.tindex.by_seq))
    broken_res = None
    for pos in range(len(seq)):
        broken = seq[:pos] + ("0" if seq[pos] == "1" else "1") + seq[pos + 1:]
        res = classify_shatr(broken, pipe.tindex)
        if res["status"] == "near_miss":
            broken_res = (pos, res)
            break
    if broken_res:
        pos, res = broken_res
        print("flipped bit at", pos, "->", res["status"])
        for c in res.get("candidates", [])[:3]:
            print({
                k: c[k]
                for k in ("meter_ar", "broken_foot_index", "expected_foot", "user_segment_bits", "suggested_feet")
            })

    out = pipe.analyze_with_llm(
        "unknown first shatr",
        "unknown second shatr",
        seq1=pipe.bundle.ardui_df["pattern"].iloc[0],
        seq2=pipe.bundle.ardui_df["pattern"].iloc[0],
        use_fuzzy=False,
        use_llm=with_llm,
    )
    print(json.dumps({
        "lookup": {k: v for k, v in out["lookup"].items() if k != "parts"},
        "llm": out["llm"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bahr_Meter Arabic Poetry Lookup + LLM CLI")
    parser.add_argument("--input-json", type=str, help="Path to JSON input (single bayt or {'bayts': [...]})")
    parser.add_argument("--shatr1", type=str, help="First shatr text")
    parser.add_argument("--shatr2", type=str, help="Second shatr text")
    parser.add_argument("--seq1", type=str, default=None, help="Optional 0/1 scansion sequence for shatr 1")
    parser.add_argument("--seq2", type=str, default=None, help="Optional 0/1 scansion sequence for shatr 2")
    parser.add_argument("--local-dir", type=str, default=os.environ.get("BAHR_DATA_DIR"), help="Local directory with parquet files")
    parser.add_argument("--lookup-path", type=str, default=os.environ.get("LOOKUP_LOCAL_PATH"), help="Direct path to Ashaar_lookup.parquet")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit lookup rows (streaming if loaded from HF)")
    parser.add_argument("--no-fuzzy", action="store_true", help="Disable rapidfuzz approximate matching")
    parser.add_argument("--no-lookup", action="store_true", help="Skip dataset lookup and run scansion only")
    parser.add_argument("--with-llm", action="store_true", help="Run Gemini LLM explanation stage")
    parser.add_argument("--demo", action="store_true", help="Run built-in verification demo")
    args = parser.parse_args()

    if args.demo or (not args.input_json and not (args.shatr1 and args.shatr2)):
        _run_demo(args.local_dir, args.lookup_path, args.max_rows, with_llm=args.with_llm)
        return

    pipe = LookupPipeline.from_sources(
        lookup_local_path=args.lookup_path,
        local_dir=args.local_dir,
        max_rows=args.max_rows,
    )

    if args.input_json:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        if "bayts" in payload:
            out = pipe.analyze_poem_with_llm(
                bayts=payload["bayts"],
                use_fuzzy=not args.no_fuzzy,
                use_lookup=not args.no_lookup,
                use_llm=args.with_llm,
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return
        shatr1 = payload["shatr_1"]
        shatr2 = payload["shatr_2"]
        seq1 = payload.get("seq_1", args.seq1)
        seq2 = payload.get("seq_2", args.seq2)
        wb1 = payload.get("word_bits_1")
        wb2 = payload.get("word_bits_2")
    else:
        shatr1, shatr2 = args.shatr1, args.shatr2
        seq1, seq2 = args.seq1, args.seq2
        wb1, wb2 = None, None

    out = pipe.analyze_with_llm(
        shatr1=shatr1,
        shatr2=shatr2,
        seq1=seq1,
        seq2=seq2,
        word_bits1=wb1,
        word_bits2=wb2,
        use_fuzzy=not args.no_fuzzy,
        use_lookup=not args.no_lookup,
        use_llm=args.with_llm,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
