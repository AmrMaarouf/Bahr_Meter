"""
data.py
-------
Step 1: load the dataset, split verses cleanly, and build/load/save the word dictionary.

The dictionary maps a word WITHOUT diacritics to its most common diacritized
stem, learned strictly from the training split to prevent data leakage.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

try:
    from . import config
    from .rules import clusters, stem_of
except ImportError:
    import config
    from rules import clusters, stem_of


# ------------------------------------------------------------------ Dataset Loading & Splitting

# Column schema for Amr's 6-column bayt-level training dataset (1 row = 1 bayt).
SIX_COL_COLUMNS: tuple[str, ...] = (
    "shatr_1_plain",
    "shatr_2_plain",
    "shatr_1_salah",
    "shatr_2_salah",
    "shatr_1_target",
    "shatr_2_target",
)

# Short vowel diacritics (fatha, damma, kasra) and shadda used for state derivation.
_SHORT_VOWELS: frozenset[str] = frozenset(("\u064e", "\u064f", "\u0650"))
_FATHA = "\u064e"
_SHADDA = "\u0651"


def derive_state(plain: str, known: str) -> str:
    """
    Derive a `'D'`/`'P'`/`'U'` state string from plain text and rule-diacritized text.

    Matches the semantics of Salah's deterministic rules + rule-based I'rab:
      - Whitespace -> `'D'` (decided; spaces never carry diacritics)
      - Bare letter (no mark in `known`) -> `'U'` (unknown; predicted by ML)
      - Shadda-only (`'ّ'`) -> `'P'` (partial; ML must still predict the vowel)
      - Fatha (`'َ'`) before a bare alef (`'ا'`) -> `'P'` (may also carry shadda)
      - Word-final single short vowel (`'َ'`, `'ُ'`, `'ِ'`) -> `'P'` (case vowel
        known, but the final consonant may still carry shadda, e.g. `الحَقِّ`)
      - All other rule-assigned marks -> `'D'` (decided)

    Raises:
        ValueError: If `clusters(known)` and `plain` do not match in length.
    """
    kc = clusters(known)
    if len(kc) != len(plain):
        raise ValueError(
            "Aligned lengths required for plain and clusters(known); "
            f"got len(plain)={len(plain)}, len(clusters(known))={len(kc)}"
        )

    n = len(plain)
    state_chars: list[str] = []
    for i, (ch, marks) in enumerate(kc):
        if ch.isspace():
            state_chars.append("D")
        elif marks == "":
            state_chars.append("U")
        elif marks == _SHADDA:
            state_chars.append("P")
        elif marks == _FATHA and i + 1 < n and plain[i + 1] == "ا":
            state_chars.append("P")
        elif (i + 1 == n or plain[i + 1].isspace()) and marks in _SHORT_VOWELS:
            state_chars.append("P")
        else:
            state_chars.append("D")
    return "".join(state_chars)


def unpack_six_column_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert Amr's 6-column bayt-level DataFrame into the standard 7-column shatr format.

    Each input bayt row `(shatr_1_*, shatr_2_*)` becomes two shatr rows sharing
    the same `src_index` (`half=1` and `half=2`) so `split_by_verse` always keeps
    both halves of a verse in the same train/val/test split.
    """
    src_indices: list[int] = []
    halves: list[int] = []
    texts: list[str] = []
    knowns: list[str] = []
    states: list[str] = []
    targets: list[str] = []

    for bayt_idx, (p1, p2, s1, s2, t1, t2) in enumerate(
        zip(
            df["shatr_1_plain"],
            df["shatr_2_plain"],
            df["shatr_1_salah"],
            df["shatr_2_salah"],
            df["shatr_1_target"],
            df["shatr_2_target"],
        )
    ):
        for half, plain, salah, target in ((1, p1, s1, t1), (2, p2, s2, t2)):
            src_indices.append(bayt_idx)
            halves.append(half)
            texts.append(plain)
            knowns.append(salah)
            states.append(derive_state(plain, salah))
            targets.append(target)

    return pd.DataFrame(
        {
            "src_index": src_indices,
            "half": halves,
            "text": texts,
            "known": knowns,
            "state": states,
            "target": targets,
            "n_overrides": [0] * len(src_indices),
        }
    )


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """
    Load a training/evaluation parquet dataset in either supported schema.

    Supports both:
      - Amr's 6-column bayt-level dataset (`Final_Data/training_dataset.parquet`),
        automatically unpacked to 2 shatr rows per verse via `unpack_six_column_df`.
      - Legacy 7-column shatr-level dataset (`Second_Phase/Layla/ml_rows.parquet`).

    Args:
        path: Optional path to the parquet file. Defaults to `config.DEFAULT_DATA_PATH`.

    Returns:
        DataFrame with `src_index`, `half`, `text`, `known`, `state`, `target`,
        and `n_overrides` columns.
    """
    dataset_path = Path(path) if path is not None else config.DEFAULT_DATA_PATH
    df = pd.read_parquet(dataset_path)
    if set(SIX_COL_COLUMNS).issubset(df.columns):
        return unpack_six_column_df(df)
    return df


def split_by_verse(
    df: pd.DataFrame,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the data into train and test sets, one verse at a time.

    Each verse has two rows (two shatrs) that share the same `src_index`.
    Splitting by verse ensures both halves of a verse always land in the
    same split, preventing leakage across shatrs.

    Args:
        df: DataFrame with a `src_index` column.
        test_ratio: Fraction of verses to put in the test set (`0.0 <= test_ratio < 1.0`).
        seed: Random seed so the split is reproducible across runs.

    Returns:
        Tuple `(train_df, test_df)`.

    Raises:
        ValueError: If `test_ratio` is outside `[0.0, 1.0)`.
    """
    if not (0.0 <= test_ratio < 1.0):
        raise ValueError(f"test_ratio must satisfy 0.0 <= test_ratio < 1.0, got {test_ratio}")

    # One entry per verse, shuffled reproducibly with `seed`
    ids = df["src_index"].drop_duplicates().sample(frac=1, random_state=seed)

    # The first `n_test` verse IDs form the held-out set
    n_test = int(len(ids) * test_ratio)
    test_ids = set(ids.iloc[:n_test])

    # True for every row belonging to a test verse
    mask = df["src_index"].isin(test_ids)
    return df[~mask], df[mask]


# ------------------------------------------------------------------ Stem Dictionary Building & I/O


def build_dictionary(
    train_df: pd.DataFrame,
    min_freq: int | None = None,
    min_confidence: float | None = None,
) -> dict[str, str]:
    """
    Map each plain word to its most common diacritized STEM (final letter left open).

    Args:
        train_df: Training DataFrame containing `"text"` and `"target"` columns.
        min_freq: Minimum total occurrences required. Defaults dynamically to `config.MIN_FREQ`.
        min_confidence: Minimum majority fraction required. Defaults dynamically to `config.MIN_CONFIDENCE`.

    Returns:
        Dictionary `{plain_word: diacritized_stem}`.
    """
    freq_threshold = config.MIN_FREQ if min_freq is None else min_freq
    conf_threshold = config.MIN_CONFIDENCE if min_confidence is None else min_confidence

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for text, target in zip(train_df["text"], train_df["target"]):
        tw, dw = text.split(), target.split()
        if len(tw) != len(dw):
            continue
        for t, d in zip(tw, dw):
            if len(t) < 2:              # one-letter words have no stem to learn
                continue
            counts[t][stem_of(d)] += 1  # count stems so case endings do not split votes

    dictionary: dict[str, str] = {}
    for word, stems in counts.items():
        total = sum(stems.values())
        best, n = stems.most_common(1)[0]
        if total >= freq_threshold and n / total >= conf_threshold:
            dictionary[word] = best
    return dictionary


def save_dictionary(d: dict[str, str], path: str | Path | None = None) -> Path:
    """
    Save the dictionary as UTF-8 JSON (`ensure_ascii=False` preserves readable Arabic).

    Args:
        d: Dictionary `{plain_word: diacritized_stem}` to persist.
        path: Optional destination file path. Defaults to `config.DICT_PATH`.

    Returns:
        Resolved `Path` to the written JSON file.
    """
    out_path = Path(path) if path is not None else config.DICT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    return out_path.resolve()


def load_dictionary(path: str | Path | None = None) -> dict[str, str]:
    """
    Load a saved UTF-8 JSON word dictionary.

    Args:
        path: Optional path to the JSON dictionary. Defaults to `config.DICT_PATH`.

    Returns:
        Dictionary `{plain_word: diacritized_stem}`.
    """
    in_path = Path(path) if path is not None else config.DICT_PATH
    with open(in_path, "r", encoding="utf-8") as f:
        return json.load(f)
