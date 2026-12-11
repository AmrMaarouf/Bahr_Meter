"""Public package exports for Bahr_Meter Second_Phase Roaa lookup & LLM stage."""

from data_loader import LOOKUP_COLS, REPO_ID, LookupDataBundle, load_all_tables, load_cfg, load_lookup_df
from llm_analyzer import (
    DEFAULT_LLM_MODELS,
    analyze_with_llm,
    build_fallback_llm_result,
    build_tts_schema,
    build_verse_schema,
    create_llm_client,
)
from lookup_index import LookupIndex, make_no_leak_index
from normalization import (
    as_list,
    check_normalization,
    clean_text,
    guide_map,
    normalize_ar,
    normalize_for_lookup,
    normalize_series,
    strip_diacritics,
    tam_label,
)
from pipeline import LookupPipeline, analyze_bayt, analyze_bayts, merge_results
from tafeelah_index import TafeelahIndex, align, classify_shatr, edit_distance, word_spans_from_bits

__all__ = [
    "DEFAULT_LLM_MODELS",
    "LOOKUP_COLS",
    "LookupDataBundle",
    "LookupIndex",
    "LookupPipeline",
    "REPO_ID",
    "TafeelahIndex",
    "align",
    "analyze_bayt",
    "analyze_bayts",
    "analyze_with_llm",
    "as_list",
    "build_fallback_llm_result",
    "build_tts_schema",
    "build_verse_schema",
    "check_normalization",
    "classify_shatr",
    "clean_text",
    "create_llm_client",
    "edit_distance",
    "guide_map",
    "load_all_tables",
    "load_cfg",
    "load_lookup_df",
    "make_no_leak_index",
    "merge_results",
    "normalize_ar",
    "normalize_for_lookup",
    "normalize_series",
    "strip_diacritics",
    "tam_label",
    "word_spans_from_bits",
]
