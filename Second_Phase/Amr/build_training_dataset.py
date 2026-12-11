"""
build_training_dataset.py -- Build Amr's 6-column Arabic poetry diacritization training dataset
by combining:
  - First_Phase/Amr/no_lookup_dataset.parquet (eff_cov1 > 0.85 & eff_cov2 > 0.85)
  - Final_Data/Ashaar_lookup.parquet          (eff_cov1 > 0.85 & eff_cov2 > 0.85)

Output columns (1 row = 1 bayt):
  1. shatr_1_plain  : first shatr without diacritics
  2. shatr_2_plain  : second shatr without diacritics
  3. shatr_1_salah  : first shatr with Salah's deterministic rules + I'rab partial diacritization
  4. shatr_2_salah  : second shatr with Salah's deterministic rules + I'rab partial diacritization
  5. shatr_1_target : first shatr with full reference diacritics
  6. shatr_2_target : second shatr with full reference diacritics
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
_SALAH_DIR = _REPO_ROOT / "Second_Phase" / "ASR" / "Salah"
_ASR_DIR = _REPO_ROOT / "Second_Phase" / "ASR"

for _p in (str(_SALAH_DIR), str(_ASR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import Grounding  # noqa: E402
import irab_analyzer  # noqa: E402
import rules  # noqa: E402

DEFAULT_NO_LOOKUP = _REPO_ROOT / "First_Phase" / "Amr" / "no_lookup_dataset.parquet"
DEFAULT_LOOKUP = _REPO_ROOT / "Final_Data" / "Ashaar_lookup.parquet"
DEFAULT_OUTPUT = _REPO_ROOT / "Final_Data" / "training_dataset.parquet"

OUTPUT_COLUMNS = [
    "shatr_1_plain",
    "shatr_2_plain",
    "shatr_1_salah",
    "shatr_2_salah",
    "shatr_1_target",
    "shatr_2_target",
]


def _load_filtered_pairs(parquet_path: Path, min_cov: float = 0.85) -> pd.DataFrame:
    """Load shatr pairs strictly above `min_cov` diacritization coverage on both shatrs."""
    cols = ["shatr_1", "shatr_2", "eff_cov1", "eff_cov2", "all_words_marked1", "all_words_marked2"]
    df = pd.read_parquet(parquet_path, columns=cols).dropna(subset=["shatr_1", "shatr_2", "eff_cov1", "eff_cov2"])
    mask = (
        (df["eff_cov1"] > min_cov)
        & (df["eff_cov2"] > min_cov)
        & df["all_words_marked1"].astype(bool)
        & df["all_words_marked2"].astype(bool)
    )
    return df.loc[mask, ["shatr_1", "shatr_2"]].reset_index(drop=True)


def _salah_rules_irab(plain_text: str) -> str:
    """Apply Salah's deterministic rules + rule-based I'rab (>95% accuracy) to one plain shatr."""
    res = irab_analyzer.prepare_shatr_with_irab(plain_text)
    return rules.render(res)


def build_training_dataframe(
    no_lookup_df: pd.DataFrame,
    lookup_df: pd.DataFrame,
    min_cov: float = 0.85,
) -> tuple[pd.DataFrame, dict]:
    """Build the deduplicated 6-column DataFrame from lookup and no-lookup DataFrames."""
    def _filter(df):
        d = df.dropna(subset=["shatr_1", "shatr_2", "eff_cov1", "eff_cov2"]).copy()
        m = (d["eff_cov1"] > min_cov) & (d["eff_cov2"] > min_cov)
        if "all_words_marked1" in d.columns and "all_words_marked2" in d.columns:
            m = m & d["all_words_marked1"].astype(bool) & d["all_words_marked2"].astype(bool)
        return d.loc[m, ["shatr_1", "shatr_2"]]

    nl_filtered = _filter(no_lookup_df)
    lk_filtered = _filter(lookup_df)
    combined = pd.concat([nl_filtered, lk_filtered], ignore_index=True)

    rows = []
    seen_plain_pairs = set()
    skipped_unaligned = 0
    skipped_duplicate = 0
    total_letters = 0
    salah_marked_letters = 0

    for raw_1, raw_2 in zip(combined["shatr_1"], combined["shatr_2"]):
        target_1 = Grounding.clean_text(raw_1, keep_diacritics=True)
        target_2 = Grounding.clean_text(raw_2, keep_diacritics=True)
        plain_1 = Grounding.strip_diacritics(target_1)
        plain_2 = Grounding.strip_diacritics(target_2)

        if not plain_1 or not plain_2:
            skipped_unaligned += 1
            continue
        if Grounding.strip_diacritics(target_1) != plain_1 or Grounding.strip_diacritics(target_2) != plain_2:
            skipped_unaligned += 1
            continue

        key = (plain_1, plain_2)
        if key in seen_plain_pairs:
            skipped_duplicate += 1
            continue
        seen_plain_pairs.add(key)

        salah_1 = _salah_rules_irab(plain_1)
        salah_2 = _salah_rules_irab(plain_2)

        if Grounding.strip_diacritics(salah_1) != plain_1 or Grounding.strip_diacritics(salah_2) != plain_2:
            skipped_unaligned += 1
            continue

        for s in (salah_1, salah_2):
            ls, ms = rules.split_marks(s)
            for ch, mk in zip(ls, ms):
                if rules.is_letter(ch):
                    total_letters += 1
                    if mk != "":
                        salah_marked_letters += 1

        rows.append((plain_1, plain_2, salah_1, salah_2, target_1, target_2))

    out_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    stats = {
        "no_lookup_rows_gt_threshold": len(nl_filtered),
        "lookup_rows_gt_threshold": len(lk_filtered),
        "output_rows": len(out_df),
        "skipped_duplicate": skipped_duplicate,
        "skipped_unaligned": skipped_unaligned,
        "total_letters": total_letters,
        "salah_visible_marked_letters": salah_marked_letters,
        "salah_visible_mark_pct": round(100.0 * salah_marked_letters / max(total_letters, 1), 2),
    }
    return out_df, stats


def build_from_files(
    no_lookup_path: Path = DEFAULT_NO_LOOKUP,
    lookup_path: Path = DEFAULT_LOOKUP,
    output_path: Path = DEFAULT_OUTPUT,
    min_cov: float = 0.85,
) -> tuple[pd.DataFrame, dict]:
    """Read source parquets, construct the 6-column dataset, and write compressed parquet."""
    cols = ["shatr_1", "shatr_2", "eff_cov1", "eff_cov2", "all_words_marked1", "all_words_marked2"]
    nl_df = pd.read_parquet(no_lookup_path, columns=cols)
    lk_df = pd.read_parquet(lookup_path, columns=cols)

    out_df, stats = build_training_dataframe(nl_df, lk_df, min_cov=min_cov)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output_path, index=False, compression="zstd")
    return out_df, stats


def main():
    parser = argparse.ArgumentParser(description="Build 6-column diacritization training dataset (>85% coverage).")
    parser.add_argument("--no-lookup", type=Path, default=DEFAULT_NO_LOOKUP)
    parser.add_argument("--lookup", type=Path, default=DEFAULT_LOOKUP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-cov", type=float, default=0.85)
    args = parser.parse_args()

    out_df, stats = build_from_files(
        no_lookup_path=args.no_lookup,
        lookup_path=args.lookup,
        output_path=args.output,
        min_cov=args.min_cov,
    )
    print(f"Saved {args.output} ({args.output.stat().st_size / (1024 * 1024):.2f} MB)")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("\nSample (head 2):")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", None)
    print(out_df.head(2).to_string())


if __name__ == "__main__":
    main()
