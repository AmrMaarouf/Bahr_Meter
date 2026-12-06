"""
Dataset and prosody-guide loaders for the Bahr_Meter lookup stage.

Supports loading from local .parquet files (e.g. mounted /app/data or Final_Data)
or directly from Hugging Face Hub (`AmrMaarouf/Bahr_Meter`).
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

REPO_ID = "AmrMaarouf/Bahr_Meter"

LOOKUP_COLS = [
    "poem_meter",
    "shatr_1",
    "shatr_2",
    "shatr_1_clean",
    "shatr_2_clean",
    "poet_name",
    "theme_id",
    "era_id",
]

# Relative paths matching hf_sync.py local layout
LOCAL_FILE_MAP = {
    "lookup": ("Final_Data/Ashaar_lookup.parquet", "Ashaar_lookup.parquet"),
    "tafeelah": ("Final_Data/Ashaar_tafeelah_clean.parquet", "Ashaar_tafeelah_clean.parquet"),
    "ardui": ("Final_Data/Ashaar_ardui.parquet", "Ashaar_ardui.parquet"),
    "foot_to_bits": ("Final_Data/Guides/foot_to_bits.parquet", "foot_to_bits.parquet"),
    "meters_guide": ("Final_Data/Guides/meters_guide.parquet", "meters_guide.parquet"),
    "era_guide": ("Final_Data/Guides/era_guide.parquet", "era_guide.parquet"),
    "theme_guide": ("Final_Data/Guides/theme_guide.parquet", "theme_guide.parquet"),
}


@dataclass
class LookupDataBundle:
    """Container holding all tables required by the lookup & tafeelah pipeline."""

    lookup_df: pd.DataFrame
    tafeelah_df: pd.DataFrame
    ardui_df: pd.DataFrame
    foot_bits_df: pd.DataFrame
    meters_guide_df: pd.DataFrame
    era_guide_df: pd.DataFrame
    theme_guide_df: pd.DataFrame


def _resolve_local_parquet(name: str, local_dir: Optional[Path]) -> Optional[Path]:
    if local_dir is None:
        return None
    for rel in LOCAL_FILE_MAP[name]:
        candidate = local_dir / rel
        if candidate.exists():
            return candidate
    return None


def load_cfg(name: str, repo_id: str = REPO_ID, local_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Load one dataset config from a local parquet directory or Hugging Face Hub."""
    local_path = _resolve_local_parquet(name, Path(local_dir) if local_dir else None)
    if local_path is not None:
        return pd.read_parquet(local_path)

    from datasets import load_dataset

    return load_dataset(repo_id, name, split="train").to_pandas()


def load_lookup_df(
    repo_id: str = REPO_ID,
    lookup_local_path: Optional[str | Path] = None,
    local_dir: Optional[str | Path] = None,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Load the main 2.37M-bayt lookup table (full, local parquet, or streamed subset)."""
    if lookup_local_path:
        df = pd.read_parquet(lookup_local_path)
    else:
        resolved = _resolve_local_parquet("lookup", Path(local_dir) if local_dir else None)
        if resolved is not None:
            df = pd.read_parquet(resolved)
            if max_rows is not None:
                df = df.iloc[:max_rows].copy()
        elif max_rows is not None:
            from datasets import load_dataset

            ds = load_dataset(repo_id, "lookup", split="train", streaming=True).take(max_rows)
            df = pd.DataFrame(list(ds))
        else:
            df = load_cfg("lookup", repo_id=repo_id)

    return df[LOOKUP_COLS]


def load_all_tables(
    repo_id: str = REPO_ID,
    lookup_local_path: Optional[str | Path] = None,
    local_dir: Optional[str | Path] = None,
    max_rows: Optional[int] = None,
) -> LookupDataBundle:
    """Load all lookup tables and guides into a LookupDataBundle."""
    dir_path = Path(local_dir) if local_dir else None
    return LookupDataBundle(
        lookup_df=load_lookup_df(
            repo_id=repo_id,
            lookup_local_path=lookup_local_path,
            local_dir=dir_path,
            max_rows=max_rows,
        ),
        tafeelah_df=load_cfg("tafeelah", repo_id=repo_id, local_dir=dir_path),
        ardui_df=load_cfg("ardui", repo_id=repo_id, local_dir=dir_path),
        foot_bits_df=load_cfg("foot_to_bits", repo_id=repo_id, local_dir=dir_path),
        meters_guide_df=load_cfg("meters_guide", repo_id=repo_id, local_dir=dir_path),
        era_guide_df=load_cfg("era_guide", repo_id=repo_id, local_dir=dir_path),
        theme_guide_df=load_cfg("theme_guide", repo_id=repo_id, local_dir=dir_path),
    )
