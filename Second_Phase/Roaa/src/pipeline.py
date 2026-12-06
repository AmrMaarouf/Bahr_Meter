"""
End-to-end Bahr_Meter lookup pipeline and Docker/CLI entrypoint.

Covers: exact bayt -> exact shatr -> fuzzy shatr -> 0/1 sequence classification
via TafeelahIndex -> multi-shatr/bayt meter intersection -> JSON output for LLM/TTS.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

from data_loader import REPO_ID, LookupDataBundle, load_all_tables
from lookup_index import LookupIndex
from normalization import check_normalization, guide_map, tam_label
from tafeelah_index import TafeelahIndex, classify_shatr


def merge_results(results: list[dict]) -> dict:
    """Intersect candidate meter IDs across multiple shatrs or bayts."""
    sets = [set(r["meter_ids"]) for r in results if r["meter_ids"]]
    if len(sets) < len(results) or not sets:
        return {"status": "broken", "meter_ids": [], "need_another_bayt": False, "parts": results}

    inter = set.intersection(*sets)
    if not inter:
        return {
            "status": "broken",
            "meter_ids": [],
            "need_another_bayt": False,
            "note": "meters of the parts do not intersect",
            "parts": results,
        }

    status = "exact" if all(r["status"] == "exact" for r in results) else "near_miss"
    return {
        "status": status,
        "meter_ids": sorted(inter),
        "need_another_bayt": len(inter) > 1,
        "parts": results,
    }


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
) -> dict:
    """Analyze one bayt using dataset lookup first, falling back to 0/1 scansion sequences."""
    out = {"asr_shatr_1": shatr1, "asr_shatr_2": shatr2, "notes": []}

    hit = lindex.lookup_bayt(shatr1, shatr2)
    if hit:
        return {
            **out,
            "status": "found_in_dataset",
            "match_type": "exact_bayt",
            "match": hit[0],
            "alternatives": hit[1:],
        }

    for s in (shatr1, shatr2):
        hit = lindex.lookup_shatr(s)
        if hit:
            return {
                **out,
                "status": "found_in_dataset",
                "match_type": "exact_shatr",
                "match": hit[0],
                "alternatives": hit[1:],
            }

    if use_fuzzy:
        for s in (shatr1, shatr2):
            f = lindex.fuzzy_shatr(s)
            if f:
                return {
                    **out,
                    "status": "found_in_dataset",
                    "match_type": "fuzzy_shatr",
                    "score": f["score"],
                    "match": f,
                    "notes": ["fuzzy match: ASR may differ slightly from the dataset text"],
                }

    if seq1 is None and seq2 is None:
        return {
            **out,
            "status": "not_in_dataset_needs_sequences",
            "notes": [
                "not found in lookup; run diacritization -> arudi -> 0/1 sequence, "
                "then call again with seq1/seq2"
            ],
        }

    parts = [
        classify_shatr(seq, tindex, wb)
        for seq, wb in ((seq1, word_bits1), (seq2, word_bits2))
        if seq
    ]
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

    out.update({
        "status": merged["status"],
        "meters": meters,
        "need_another_bayt": merged["need_another_bayt"],
        "parts": parts,
    })
    if merged["need_another_bayt"]:
        out["notes"].append("more than one meter fits: ask for another bayt and merge with merge_results()")
    return out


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
        )


def _run_demo(
    local_dir: Optional[str],
    lookup_local_path: Optional[str],
    max_rows: Optional[int],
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
    hit = pipe.analyze(r["shatr_1"], r["shatr_2"], use_fuzzy=False)
    print("sample lookup match_type:", hit["match_type"])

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

    out = pipe.analyze(
        "unknown first shatr",
        "unknown second shatr",
        seq1=pipe.bundle.ardui_df["pattern"].iloc[0],
        seq2=pipe.bundle.ardui_df["pattern"].iloc[0],
        use_fuzzy=False,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "parts"}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bahr_Meter Arabic Poetry Lookup Stage CLI")
    parser.add_argument("--input-json", type=str, help="Path to JSON input with shatr_1, shatr_2, optional seq_1/seq_2")
    parser.add_argument("--shatr1", type=str, help="First shatr text")
    parser.add_argument("--shatr2", type=str, help="Second shatr text")
    parser.add_argument("--seq1", type=str, default=None, help="Optional 0/1 scansion sequence for shatr 1")
    parser.add_argument("--seq2", type=str, default=None, help="Optional 0/1 scansion sequence for shatr 2")
    parser.add_argument("--local-dir", type=str, default=os.environ.get("BAHR_DATA_DIR"), help="Local directory with parquet files")
    parser.add_argument("--lookup-path", type=str, default=os.environ.get("LOOKUP_LOCAL_PATH"), help="Direct path to Ashaar_lookup.parquet")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit lookup rows (streaming if loaded from HF)")
    parser.add_argument("--no-fuzzy", action="store_true", help="Disable rapidfuzz approximate matching")
    parser.add_argument("--demo", action="store_true", help="Run built-in verification demo")
    args = parser.parse_args()

    if args.demo or (not args.input_json and not (args.shatr1 and args.shatr2)):
        _run_demo(args.local_dir, args.lookup_path, args.max_rows)
        return

    if args.input_json:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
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

    pipe = LookupPipeline.from_sources(
        lookup_local_path=args.lookup_path,
        local_dir=args.local_dir,
        max_rows=args.max_rows,
    )
    out = pipe.analyze(
        shatr1=shatr1,
        shatr2=shatr2,
        seq1=seq1,
        seq2=seq2,
        word_bits1=wb1,
        word_bits2=wb2,
        use_fuzzy=not args.no_fuzzy,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
