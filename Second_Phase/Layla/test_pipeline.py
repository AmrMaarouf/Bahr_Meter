"""
test_pipeline.py
----------------
Black-box acceptance, regression, and end-to-end integration tests for the
`Second_Phase.Layla` package.

Works identically when executed from the repository root:
    pytest -v -p no:cacheprovider Second_Phase/Layla/
and when executed directly from inside `Second_Phase/Layla/`:
    cd Second_Phase/Layla && pytest -v -p no:cacheprovider

All tests treat `ml_rows.parquet`, `dictionary.json`, and `model.pt` as
read-only artifacts; any filesystem writes are isolated to `tmp_path`.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest
import torch

try:
    from . import (
        arudi,
        config,
        data,
        evaluation,
        ml,
        pipeline,
        rules,
        sequence,
        train,
    )
    from .pipeline import ProsodyPipeline, ShatrResult
except ImportError:
    import arudi
    import config
    import data
    import evaluation
    import ml
    import pipeline
    import rules
    import sequence
    import train
    from pipeline import ProsodyPipeline, ShatrResult

LAYLA_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAYLA_DIR.parent.parent


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file for read-only verification."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def dataset_df() -> pd.DataFrame:
    """Load `ml_rows.parquet` once for read-only integration checks."""
    return data.load_dataset()


@pytest.fixture(scope="module")
def split_dfs(dataset_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the canonical verse-level train/test split."""
    return data.split_by_verse(
        dataset_df, test_ratio=config.TEST_RATIO, seed=config.SEED
    )


@pytest.fixture(scope="module")
def disk_dictionary() -> dict[str, str]:
    """Load `dictionary.json` from disk."""
    return data.load_dictionary()


@pytest.fixture(scope="module")
def pretrained_checkpoint() -> tuple[ml.DiacModel, dict[str, int], dict[str, int]]:
    """Load `model.pt` once on CPU/GPU in eval mode."""
    return ml.load_checkpoint(device="cpu")


@pytest.fixture(scope="module")
def pretrained_pipeline(
    pretrained_checkpoint: tuple[ml.DiacModel, dict[str, int], dict[str, int]],
    disk_dictionary: dict[str, str],
) -> ProsodyPipeline:
    """Build a `ProsodyPipeline` backed by the pre-trained model and dictionary."""
    model, char2id, label2id = pretrained_checkpoint
    return ProsodyPipeline(model, char2id, label2id, dictionary=disk_dictionary)


# ------------------------------------------------------------------ 1. Config & Package Init


def test_config_paths_and_defaults():
    """Verify `config` paths resolve cleanly and `TEST_RATIO == 0.1`."""
    assert isinstance(config.MODEL_PATH, Path)
    assert config.MODEL_PATH.is_absolute()
    assert config.MODEL_PATH.parent == LAYLA_DIR
    assert config.MODEL_PATH.name == "model.pt"
    assert config.DICT_PATH == LAYLA_DIR / "dictionary.json"
    assert config.ML_ROWS_PATH == LAYLA_DIR / "ml_rows.parquet"
    assert config.TRAINING_DATASET_PATH == REPO_ROOT / "Final_Data" / "training_dataset.parquet"
    expected_default = (
        config.TRAINING_DATASET_PATH
        if config.TRAINING_DATASET_PATH.is_file()
        else config.ML_ROWS_PATH
    )
    assert config.DEFAULT_DATA_PATH == expected_default
    assert config.TEST_RATIO == 0.1


def test_package_import_has_no_eager_side_effects():
    """Importing `Second_Phase.Layla` lazily must not import torch or load model.pt."""
    code = (
        "import sys; "
        "import Second_Phase.Layla as pkg; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
        "assert 'Second_Phase.Layla.ml' not in sys.modules, 'ml imported eagerly'; "
        "assert 'ProsodyPipeline' in dir(pkg); "
        "assert pkg.config.TEST_RATIO == 0.1"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dual_import_exposes_consistent_symbols():
    """Modules imported via Section 4.1 dual-import pattern expose expected APIs."""
    assert hasattr(pipeline, "ProsodyPipeline")
    assert hasattr(pipeline, "ShatrResult")
    assert hasattr(evaluation, "evaluate_end_to_end")
    assert callable(arudi.to_arudi)
    assert callable(sequence.shatr_to_sequence)


# ------------------------------------------------------------------ 2. Rules & Data


def test_stem_of_empty_and_non_empty():
    """`stem_of('')` returns '' safely without IndexError, and strips only final marks."""
    assert rules.stem_of("") == ""
    assert rules.stem_of("كِتَابٌ") == "كِتَاب"
    assert rules.stem_of("مَدَّ") == "مَد"


def test_apply_dictionary_edge_cases_and_validation():
    """`apply_dictionary` handles '' and raises ValueError on misaligned lengths."""
    assert rules.apply_dictionary("", "", "", {"كتب": "كَتَب"}) == ("", "")

    with pytest.raises(ValueError, match="Aligned lengths"):
        rules.apply_dictionary("كتب", "كت", "UUU", {})

    with pytest.raises(ValueError, match="Aligned lengths"):
        rules.apply_dictionary("كتب", "كتب", "UU", {})

    # Dictionary fills non-'D' stem letters and leaves the final letter open.
    known_out, state_out = rules.apply_dictionary(
        "كتب علم", "كتب علم", "UUUUUUU", {"كتب": "كَتَب"}
    )
    assert state_out == "DDUUUUU"
    assert rules.clusters(known_out)[:3] == [["ك", "َ"], ["ت", "َ"], ["ب", ""]]


def test_apply_dictionary_df_non_mutating(disk_dictionary: dict[str, str]):
    """`apply_dictionary_df` updates known/state without mutating input df or target."""
    df = pd.DataFrame(
        {
            "text": ["في البيت"],
            "known": ["في البيت"],
            "state": ["UUDUUUUU"],
            "target": ["فِي الْبَيْتِ"],
        }
    )
    orig_known = df["known"].copy()
    orig_state = df["state"].copy()
    orig_target = df["target"].copy()

    updated = rules.apply_dictionary_df(df, disk_dictionary)

    assert df["known"].equals(orig_known)
    assert df["state"].equals(orig_state)
    assert updated["target"].equals(orig_target)
    assert updated.loc[0, "state"] != orig_state.iloc[0] or updated.loc[0, "known"] != orig_known.iloc[0]

    empty_df = df.iloc[:0].copy()
    assert rules.apply_dictionary_df(empty_df, disk_dictionary).empty


def test_orthographic_closed_class_tables_are_aligned():
    """Every entry in CLOSED_CLASS_WORDS and LI_RELATIVE_WORDS aligns with base letters."""
    for table in (rules.CLOSED_CLASS_WORDS, rules.LI_RELATIVE_WORDS):
        for word, (known_word, state_word) in table.items():
            word_clusters = rules.clusters(known_word)
            assert len(word_clusters) == len(word) == len(state_word), word
            assert [ch for ch, _ in word_clusters] == list(word), word
            assert set(state_word) <= {"D", "P", "U"}, word


def test_apply_orthographic_rules_cases_and_guards():
    """`apply_orthographic_rules` handles articles, alef, closed words, and guards."""
    assert rules.apply_orthographic_rules("") == ("", "")

    # Definite articles (moon and sun letters, with/without prefixes)
    k_moon, s_moon = rules.apply_orthographic_rules("القمر بالغفران")
    assert k_moon == "الْقمر بِالْغفرَان"
    assert s_moon == "DDUUUDDDDUUPDU"

    k_sun, s_sun = rules.apply_orthographic_rules("الشمس والنجود")
    assert k_sun == "الشّمس وَالنّجود"
    assert s_sun == "DDPUUDDDDPUUU"

    k_pref, s_pref = rules.apply_orthographic_rules("وباليمين وللشعب للرصيف")
    assert k_pref == "وَبِالْيمين وَلِلشّعب لِلرّصيف"
    assert s_pref == "D".join(["DDDDUUUU", "DDUPUU", "DUPUUU"])

    # False-'ال' exceptions must not trigger definite article rules (internal alef still applies).
    k_false, s_false = rules.apply_orthographic_rules("والده كالحا")
    assert k_false == "والده كَالحا"
    assert s_false == "D".join(["UUUUU", "PDUUU"])

    # Internal bare alef adds fatha ('P') except after و/ا or initial ب/ل.
    k_alef, s_alef = rules.apply_orthographic_rules("لنابض صالح الزوال بارد لاحت")
    assert k_alef == "لنَابض صَالح الزّوال بارد لاحت"
    assert s_alef == "D".join(["UPDUU", "PDUU", "DDPUUU", "UUUU", "UUUU"])

    # Closed-class words and prefixed variants
    k_closed, s_closed = rules.apply_orthographic_rules("في على لم والذي للتي وإلى")
    assert k_closed == "فِي عَلَى لَمْ وَالَّذِي لِلَّتِي وَإِلَى"
    assert s_closed == "D".join(["DU", "DDU", "DD", "DDDDU", "DDDU", "DDDU"])

    # Existing 'D' and user-supplied 'P' positions must never be overwritten.
    k_keep, s_keep = rules.apply_orthographic_rules(
        "في القمر", known="فُي الْقمر", state="PUDDDUUU"
    )
    assert k_keep == "فُي الْقمر"
    assert s_keep == "PUDDDUUU"

    # Validation errors on half-specified or misaligned inputs.
    with pytest.raises(ValueError, match="provided together"):
        rules.apply_orthographic_rules("كتب", known="كتب", state=None)
    with pytest.raises(ValueError, match="provided together"):
        rules.apply_orthographic_rules("كتب", known=None, state="UUU")
    with pytest.raises(ValueError, match="Aligned lengths"):
        rules.apply_orthographic_rules("كتب", known="كتب", state="UU")


def test_derive_state_and_unpack_six_column_df():
    """Verify `derive_state` semantics and 6-column bayt unpacking into shatr rows."""
    # Space -> D, shadda-only -> P, fatha before bare alef -> P, word-end single vowel -> P, other marks -> D, bare -> U
    plain = "في السماء القمر"
    known = "فِي السّمَاء الْقمرِ"
    state = data.derive_state(plain, known)
    assert state == "D".join(["DU", "UUPPUU", "UDUUP"])

    with pytest.raises(ValueError, match="Aligned lengths"):
        data.derive_state("كتب", "كت")

    six_df = pd.DataFrame(
        {
            "shatr_1_plain": ["في القمر"],
            "shatr_2_plain": ["الشمس"],
            "shatr_1_salah": ["فِي الْقمرِ"],
            "shatr_2_salah": ["الشّمس"],
            "shatr_1_target": ["فِي الْقَمَرِ"],
            "shatr_2_target": ["الشَّمْسُ"],
        }
    )
    unpacked = data.unpack_six_column_df(six_df)
    assert list(unpacked.columns) == [
        "src_index",
        "half",
        "text",
        "known",
        "state",
        "target",
        "n_overrides",
    ]
    assert len(unpacked) == 2
    assert list(unpacked["src_index"]) == [0, 0]
    assert list(unpacked["half"]) == [1, 2]
    assert unpacked.loc[0, "state"] == "DUDUDUUP"
    assert unpacked.loc[1, "state"] == "UUPUU"


def test_load_dataset_and_split_by_verse(
    dataset_df: pd.DataFrame,
    split_dfs: tuple[pd.DataFrame, pd.DataFrame],
):
    """`load_dataset` loads the default dataset (and legacy `ml_rows.parquet`) and splits by verse."""
    expected_cols = [
        "src_index",
        "half",
        "text",
        "known",
        "state",
        "target",
        "n_overrides",
    ]
    assert list(dataset_df.columns) == expected_cols
    if config.DEFAULT_DATA_PATH == config.TRAINING_DATASET_PATH:
        assert len(dataset_df) == 159730
    else:
        assert len(dataset_df) == 25494

    # Backward compatibility: explicit loading of legacy ml_rows.parquet when present on disk.
    if config.ML_ROWS_PATH.is_file():
        legacy_df = data.load_dataset(config.ML_ROWS_PATH)
        assert len(legacy_df) == 25494
        assert list(legacy_df.columns) == expected_cols

    train_df, test_df = split_dfs
    assert len(train_df) + len(test_df) == len(dataset_df)
    train_verses = set(train_df["src_index"])
    test_verses = set(test_df["src_index"])
    assert train_verses.isdisjoint(test_verses)

    # Zero test ratio keeps all verses in train_df.
    tr0, te0 = data.split_by_verse(dataset_df.head(40), test_ratio=0.0, seed=config.SEED)
    assert len(tr0) == 40
    assert len(te0) == 0

    for bad_ratio in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="test_ratio"):
            data.split_by_verse(dataset_df.head(20), test_ratio=bad_ratio)


def test_build_dictionary_matches_disk_and_respects_dynamic_config(
    split_dfs: tuple[pd.DataFrame, pd.DataFrame],
    disk_dictionary: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
):
    """Default `build_dictionary` matches `dictionary.json` and honors dynamic config."""
    train_df, _ = split_dfs
    built = data.build_dictionary(train_df)
    assert built == disk_dictionary

    tiny_df = pd.DataFrame(
        {
            "text": ["كتب علم", "كتب علم"],
            "target": ["كَتَبَ عِلْمٌ", "كَتَبَ عِلْمُ"],
        }
    )
    monkeypatch.setattr(config, "MIN_FREQ", 3)
    assert data.build_dictionary(tiny_df) == {}

    monkeypatch.setattr(config, "MIN_FREQ", 2)
    monkeypatch.setattr(config, "MIN_CONFIDENCE", 0.99)
    assert data.build_dictionary(tiny_df) == {"كتب": "كَتَب", "علم": "عِلْم"}

    # Unaligned word-count rows are skipped cleanly.
    bad_df = pd.DataFrame({"text": ["كتب"], "target": ["كَتَبَ عِلْمٌ"]})
    assert data.build_dictionary(bad_df, min_freq=1, min_confidence=0.5) == {}


def test_save_and_load_dictionary_roundtrip(tmp_path: Path):
    """`save_dictionary` and `load_dictionary` round-trip UTF-8 Arabic in `tmp_path`."""
    sample = {"كتاب": "كِتَاب", "شمس": "شَمْس"}
    out = data.save_dictionary(sample, tmp_path / "nested" / "dict.json")
    assert out.is_file()
    assert data.load_dictionary(out) == sample


# ------------------------------------------------------------------ 3. Arudi & Sequence


def test_arudi_and_sequence_none_and_empty_guards():
    """`clean`, `to_arudi`, `to_sequence`, and `shatr_to_sequence` handle None/empty."""
    assert arudi.clean(None) == ""
    assert arudi.clean("") == ""
    assert arudi.to_arudi(None) == ""
    assert arudi.to_arudi("") == ""
    assert sequence.to_sequence(None) == ""
    assert sequence.to_sequence("") == ""
    assert sequence.shatr_to_sequence(None) == ""
    assert sequence.shatr_to_sequence("") == ""


def test_connect_wasl_single_letter_prev_guard():
    """`connect_wasl` handles single-letter previous words without IndexError."""
    prev_madd_like = [arudi.Sym("و")]
    word = [arudi.Sym("ا"), arudi.Sym("ل", sukun=True), arudi.Sym("ب")]
    arudi.connect_wasl(prev_madd_like, word, "وا")
    assert prev_madd_like[0].vowel == arudi.KASRA
    assert len(word) == 2

    prev_min_like = [arudi.Sym("ن")]
    word2 = [arudi.Sym("ا"), arudi.Sym("ل", sukun=True)]
    arudi.connect_wasl(prev_min_like, word2, "من")
    assert prev_min_like[0].vowel == arudi.KASRA
    assert len(word2) == 1

    # End-to-end through to_arudi with single-letter sakin word before wasl.
    assert arudi.to_arudi("وْ الْبَيْتِ") != ""


def test_sequence_wasl_alef_and_force_start():
    """Alef wasla U+0671 is in LETTERS, and `force_start` controls position 0."""
    assert "\u0671" in sequence.LETTERS
    assert sequence.to_sequence("\u0671\u0644\u0652\u0628\u064e\u064a\u0652\u062a\u064f", force_start=False).startswith("0")
    assert sequence.to_sequence("\u0671\u0644\u0652\u0628\u064e\u064a\u0652\u062a\u064f", force_start=True).startswith("1")

    # Initial letter with explicit sukun keeps '0' only when force_start=False.
    assert sequence.shatr_to_sequence("بْيْتٌ", force_start=False).startswith("0")
    assert sequence.shatr_to_sequence("بْيْتٌ", force_start=True).startswith("1")
    assert sequence.problems("") == ["empty"]
    assert sequence.problems("10001") == ["three silent letters in a row"]


# ------------------------------------------------------------------ 4. ML & Training


def test_diac_dataset_validation_and_long_tensors():
    """`DiacDataset` validates alignment and emits `torch.long` tensors even on ''."""
    char2id = {"<pad>": 0, "<unk>": 1, "ك": 2}
    label2id = {"": 0, "\u064e": 1}

    bad_df = pd.DataFrame(
        {"text": ["ك"], "known": ["ك"], "state": ["UU"], "target": ["كَ"]}
    )
    with pytest.raises(ValueError, match="Aligned lengths"):
        ml.DiacDataset(bad_df, char2id, label2id)

    bad_target_df = pd.DataFrame(
        {"text": ["ك"], "known": ["ك"], "state": ["U"], "target": ["كَب"]}
    )
    with pytest.raises(ValueError, match="Aligned length required for row_marks\\(target\\)"):
        ml.DiacDataset(bad_target_df, char2id, label2id)

    ds = ml.DiacDataset(
        pd.DataFrame(
            {
                "text": ["", "ك"],
                "known": ["", "ك"],
                "state": ["", "U"],
                "target": ["", "كَ"],
            }
        ),
        char2id,
        label2id,
    )
    for idx in range(len(ds)):
        c, s, k, y = ds[idx]
        assert c.dtype == torch.long
        assert s.dtype == torch.long
        assert k.dtype == torch.long
        assert y.dtype == torch.long


def test_diac_model_single_layer_emits_no_dropout_warning(monkeypatch: pytest.MonkeyPatch):
    """`DiacModel` with `LAYERS=1` suppresses PyTorch's LSTM dropout warning."""
    monkeypatch.setattr(config, "LAYERS", 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ml.DiacModel(n_chars=10, n_labels=5)
        x = torch.zeros((2, 4), dtype=torch.long)
        out = model(x, x, x)
        assert out.shape == (2, 4, 5)
    lstm_warnings = [w for w in caught if "dropout option adds dropout" in str(w.message)]
    assert lstm_warnings == []


def test_predict_row_and_batch_parity_and_validation(
    pretrained_checkpoint: tuple[ml.DiacModel, dict[str, int], dict[str, int]],
    split_dfs: tuple[pd.DataFrame, pd.DataFrame],
):
    """`predict_row` handles '', validates alignment, and matches `predict_batch`."""
    model, char2id, label2id = pretrained_checkpoint
    assert ml.predict_row(model, "", "", "", char2id, label2id) == ""

    with pytest.raises(ValueError, match="Aligned lengths"):
        ml.predict_row(model, "كتب", "كتب", "UU", char2id, label2id)

    _, test_df = split_dfs
    sample = test_df.head(12)
    triples = list(zip(sample["text"], sample["known"], sample["state"]))
    triples_with_empty = [("", "", "")] + triples + [("", "", "")]

    batch_preds = ml.predict_batch(
        model, triples_with_empty, char2id, label2id, batch_size=4
    )
    row_preds = [
        ml.predict_row(model, t, k, s, char2id, label2id)
        for t, k, s in triples_with_empty
    ]
    assert batch_preds == row_preds
    assert batch_preds[0] == "" and batch_preds[-1] == ""
    assert ml.predict_batch(model, [], char2id, label2id) == []


def test_partial_mark_superset_constraint_on_real_rows(
    pretrained_checkpoint: tuple[ml.DiacModel, dict[str, int], dict[str, int]],
    split_dfs: tuple[pd.DataFrame, pd.DataFrame],
):
    """On real `'P'` positions (including shadda), `predict_row` preserves known marks."""
    model, char2id, label2id = pretrained_checkpoint
    _, test_df = split_dfs

    # Pick real rows from `ml_rows.parquet` that contain `'P'` with shadda (`\u0651`).
    shadda = "\u0651"
    p_rows = []
    for text, known, state in zip(test_df["text"], test_df["known"], test_df["state"]):
        if "P" not in state:
            continue
        km = ml.row_marks(known)
        if any(s == "P" and shadda in m for s, m in zip(state, km)):
            p_rows.append((text, known, state))
        if len(p_rows) >= 25:
            break

    assert len(p_rows) > 0, "Expected real test rows with `'P'` shadda positions"

    checked_shadda = 0
    for text, known, state in p_rows:
        pred = ml.predict_row(
            model, text, known, state, char2id, label2id, constrain_partial=True
        )
        known_marks = ml.row_marks(known)
        pred_marks = ml.row_marks(pred)
        assert len(pred_marks) == len(text)
        for s, km, pm in zip(state, known_marks, pred_marks):
            if s == "D":
                assert pm == km
            elif s == "P" and km != "":
                assert set(km) <= set(pm)
                if shadda in km:
                    assert shadda in pm
                    checked_shadda += 1

    assert checked_shadda >= 25


def test_load_checkpoint_and_train_edge_cases(
    dataset_df: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify `load_checkpoint`, empty `run_epoch`, `val_acc == 0`, and `save=False`."""
    model, char2id, label2id = ml.load_checkpoint(device="cpu")
    assert not model.training
    assert len(char2id) == 39
    assert len(label2id) == 16

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=ml.IGNORE)
    empty_ds = ml.DiacDataset(
        dataset_df.iloc[:0].copy(), char2id, label2id
    )
    empty_loader = torch.utils.data.DataLoader(empty_ds, batch_size=2)
    assert train.run_epoch(model, empty_loader, torch.device("cpu"), loss_fn) == (0.0, 0.0)

    # All-'D' rows also yield count == 0 -> (0.0, 0.0) without ZeroDivisionError.
    all_d_df = pd.DataFrame(
        {
            "src_index": [1, 2],
            "half": [1, 1],
            "text": ["كتب", "علم"],
            "known": ["كَتَبَ", "عِلْمٌ"],
            "state": ["DDD", "DDD"],
            "target": ["كَتَبَ", "عِلْمٌ"],
            "n_overrides": [0, 0],
        }
    )
    all_d_loader = torch.utils.data.DataLoader(
        ml.DiacDataset(all_d_df, char2id, label2id),
        batch_size=2,
        collate_fn=ml.collate,
    )
    assert train.run_epoch(model, all_d_loader, torch.device("cpu"), loss_fn) == (0.0, 0.0)

    # `train` with val_acc == 0.0 (explicitly checked via run_epoch stub) and save=False
    # must not crash or touch config.MODEL_PATH.
    sub = dataset_df.head(40).copy()
    tr_sub, va_sub = data.split_by_verse(sub, test_ratio=0.2, seed=42)
    monkeypatch.setattr(train, "run_epoch", lambda *a, **kw: (1.0, 0.0))
    m_nosave, c2i, l2i = train.train(tr_sub, va_sub, epochs=1, save=False)
    assert not m_nosave.training
    assert len(c2i) > 2 and len(l2i) >= 1

    # Saving to a custom `model_path` writes only to `tmp_path`.
    out_pt = tmp_path / "custom" / "m.pt"
    train.train(tr_sub, va_sub, epochs=0, model_path=out_pt, save=True)
    assert out_pt.is_file()
    loaded_m, loaded_c, loaded_l = ml.load_checkpoint(out_pt, device="cpu")
    assert loaded_c == c2i and loaded_l == l2i
    assert not loaded_m.training


# ------------------------------------------------------------------ 5. Evaluation


def test_evaluation_metrics_and_empty_safety(
    pretrained_checkpoint: tuple[ml.DiacModel, dict[str, int], dict[str, int]],
    disk_dictionary: dict[str, str],
    split_dfs: tuple[pd.DataFrame, pd.DataFrame],
):
    """Verify evaluation functions on held-out rows and empty DataFrames."""
    model, char2id, label2id = pretrained_checkpoint
    train_df, test_df = split_dfs
    sample_test = rules.apply_dictionary_df(test_df.head(80), disk_dictionary)

    dict_m = evaluation.evaluate_dictionary(disk_dictionary, test_df.head(80))
    assert set(dict_m.keys()) == {
        "n_words",
        "coverage",
        "stem_accuracy",
        "full_word_accuracy",
        "d_share_before",
        "d_share_after",
    }
    assert 0.0 <= dict_m["coverage"] <= 1.0
    assert 0.0 <= dict_m["stem_accuracy"] <= 1.0
    assert dict_m["d_share_after"] >= dict_m["d_share_before"]

    base_m = evaluation.majority_baseline(train_df.head(200), sample_test)
    assert set(base_m.keys()) == {"label", "accuracy", "n_train_open", "n_eval_open"}
    assert 0.0 <= base_m["accuracy"] <= 1.0

    mod_m = evaluation.evaluate_model(model, sample_test, char2id, label2id, device="cpu")
    expected_keys = {
        "n_rows",
        "open_loss",
        "open_accuracy",
        "char_accuracy",
        "der",
        "char_accuracy_al_norm",
        "der_al_norm",
        "word_accuracy",
        "shatr_accuracy",
        "sequence_accuracy",
        "problem_rate",
        "meter_valid_rate",
    }
    assert set(mod_m.keys()) == expected_keys
    assert mod_m["n_rows"] == 80.0
    for key in (
        "open_accuracy",
        "char_accuracy",
        "der",
        "char_accuracy_al_norm",
        "der_al_norm",
        "word_accuracy",
        "shatr_accuracy",
        "sequence_accuracy",
        "problem_rate",
    ):
        assert 0.0 <= mod_m[key] <= 1.0
    assert mod_m["der"] == pytest.approx(1.0 - mod_m["char_accuracy"])
    assert mod_m["der_al_norm"] == pytest.approx(1.0 - mod_m["char_accuracy_al_norm"])
    assert mod_m["char_accuracy_al_norm"] >= mod_m["char_accuracy"]
    if mod_m["meter_valid_rate"] is not None:
        assert 0.0 <= mod_m["meter_valid_rate"] <= 1.0

    # Empty DataFrame zero-division safety across all evaluators.
    empty_df = test_df.iloc[:0].copy()
    empty_dict_m = evaluation.evaluate_dictionary(disk_dictionary, empty_df)
    assert all(v == 0.0 for v in empty_dict_m.values())

    empty_base_m = evaluation.majority_baseline(empty_df, empty_df)
    assert empty_base_m == {
        "label": "",
        "accuracy": 0.0,
        "n_train_open": 0,
        "n_eval_open": 0,
    }

    empty_mod_m = evaluation.evaluate_model(model, empty_df, char2id, label2id, device="cpu")
    assert empty_mod_m["n_rows"] == 0.0
    assert empty_mod_m["char_accuracy"] == 0.0
    assert empty_mod_m["der"] == 0.0


def test_evaluate_end_to_end_and_format_report(dataset_df: pd.DataFrame):
    """`evaluate_end_to_end(limit=100)` produces a valid report formatted by `format_report`."""
    report = evaluation.evaluate_end_to_end(df=dataset_df, limit=100)
    assert report["n_test_rows"] == 100
    assert report["apply_dict"] is True
    assert report["model"]["der"] == pytest.approx(
        1.0 - report["model"]["char_accuracy"]
    )
    text = evaluation.format_report(report)
    assert "=== Evaluation Report ===" in text
    assert "[Dictionary]" in text
    assert "[Model & Prosody]" in text


# ------------------------------------------------------------------ 6. Pipeline & CLIs


def test_pipeline_from_pretrained_and_prepare_inputs(
    pretrained_pipeline: ProsodyPipeline,
    disk_dictionary: dict[str, str],
):
    """Verify `from_pretrained` and `prepare_inputs` normalization & error handling."""
    loaded = ProsodyPipeline.from_pretrained(device="cpu")
    assert loaded.dictionary == disk_dictionary
    assert len(loaded.dictionary) > 0

    assert loaded.prepare_inputs("") == ("", "", "")

    # Bare text: spaces get 'D', non-covered bare letters get 'U'.
    p_text, p_known, p_state = loaded.prepare_inputs("كتب علم", apply_dict=False)
    assert p_text == "كتب علم"
    assert p_known == "كتب علم"
    assert p_state == "UUUDUUU"

    # Partially diacritized text: preserves user marks as 'P' and strips stray tashkeel.
    raw_partial = "\u064E كِتبَ"
    pt, pk, ps = pretrained_pipeline.prepare_inputs(raw_partial, apply_dict=False)
    assert pt == " كتب"
    assert ps == "DPUP"
    assert ml.row_marks(pk) == ["", "\u0650", "", "\u064e"]

    # Half-specified known/state raises ValueError.
    with pytest.raises(ValueError, match="provided together"):
        loaded.prepare_inputs("كتب", known="كتب", state=None)
    with pytest.raises(ValueError, match="provided together"):
        loaded.prepare_inputs("كتب", known=None, state="UUU")

    # Raw text with `apply_rules=True` vs `apply_rules=False` (even with `apply_dict=False`).
    rt_on, rk_on, rs_on = loaded.prepare_inputs(
        "الشمس في السماء", apply_dict=False, apply_rules=True
    )
    assert rt_on == "الشمس في السماء"
    assert rk_on == "الشّمس فِي السّمَاء"
    assert rs_on == "DDPUUDDUDDDPPDU"

    rt_off, rk_off, rs_off = loaded.prepare_inputs(
        "الشمس في السماء", apply_dict=False, apply_rules=False
    )
    assert rt_off == "الشمس في السماء"
    assert rk_off == "الشمس في السماء"
    assert rs_off == "UUUUUDUUDUUUUUU"


def test_pipeline_predict_and_predict_dataframe(
    pretrained_pipeline: ProsodyPipeline,
    split_dfs: tuple[pd.DataFrame, pd.DataFrame],
):
    """Verify `predict` and `predict_dataframe` for raw and rule-annotated inputs."""
    res = pretrained_pipeline.predict("قفا نبك من ذكرى حبيب ومنزل")
    assert isinstance(res, ShatrResult)
    assert res.diacritized != ""
    assert res.arudi != ""
    assert set(res.sequence) <= {"0", "1"}
    assert isinstance(res.problems, list)

    # `force_start` passes through to `sequence.to_sequence`, not `to_arudi`.
    res_fs_true = pretrained_pipeline.predict("بيت", known="بْيْتٌ", state="DDD", apply_dict=False, force_start=True)
    res_fs_false = pretrained_pipeline.predict("بيت", known="بْيْتٌ", state="DDD", apply_dict=False, force_start=False)
    assert res_fs_true.sequence.startswith("1")
    assert res_fs_false.sequence.startswith("0")

    # DataFrame with "text" only.
    raw_df = pd.DataFrame({"text": ["قفا نبك", "على قدر أهل العزم"]})
    raw_out = pretrained_pipeline.predict_dataframe(raw_df)
    assert list(raw_out.columns) == ["text", "diacritized", "arudi", "sequence", "problems"]
    assert len(raw_out) == 2

    # DataFrame with ("text", "known", "state") from real held-out rows.
    _, test_df = split_dfs
    sub_df = test_df[["text", "known", "state"]].head(6).copy()
    ann_out = pretrained_pipeline.predict_dataframe(sub_df)
    assert len(ann_out) == 6
    for idx, row in ann_out.iterrows():
        single = pretrained_pipeline.predict(row["text"], row["known"], row["state"])
        assert row["diacritized"] == single.diacritized
        assert row["sequence"] == single.sequence

    # Empty DataFrame and missing/half-specified column validations.
    empty_out = pretrained_pipeline.predict_dataframe(raw_df.iloc[:0])
    assert empty_out.empty
    assert {"diacritized", "arudi", "sequence", "problems"}.issubset(empty_out.columns)

    with pytest.raises(ValueError, match="'text'"):
        pretrained_pipeline.predict_dataframe(pd.DataFrame({"known": ["ا"]}))
    with pytest.raises(ValueError, match="both 'known' and 'state'"):
        pretrained_pipeline.predict_dataframe(pd.DataFrame({"text": ["ا"], "known": ["ا"]}))

    # Direct integration with Salah's live prepare_shatr_with_irab dict format.
    salah_sample = {
        "letters": list("في القمر"),
        "marks": ["\u0650", "", "", "", "\u0652", "", "", "\u0650"],
        "state": ["done", "predict", "done", "done", "done", "predict", "predict", "partial"],
    }
    salah_out = pretrained_pipeline.predict_from_salah(salah_sample, apply_dict=False)
    assert isinstance(salah_out, ShatrResult)
    assert salah_out.text == "في القمر"
    assert salah_out.state == "DUDDDUUP"
    assert set(salah_out.sequence) <= {"0", "1"}

    with pytest.raises(ValueError, match="must contain key"):
        pretrained_pipeline.predict_from_salah({"letters": ["ا"], "marks": [""]})
    with pytest.raises(ValueError, match="Aligned lengths"):
        pretrained_pipeline.predict_from_salah({"letters": ["ا"], "marks": [""], "state": []})
    with pytest.raises(ValueError, match="Unknown Salah state"):
        pretrained_pipeline.predict_from_salah({"letters": ["ا"], "marks": [""], "state": ["bad"]})


def test_run_training_pipeline_isolated_to_tmp_path(tmp_path: Path):
    """`run_training_pipeline` runs cleanly with `save=False` and `save=True` in `tmp_path`."""
    summary_nosave = pipeline.run_training_pipeline(
        epochs=1, save=False, limit=300
    )
    assert summary_nosave["saved"] is False
    assert summary_nosave["n_train_rows"] + summary_nosave["n_test_rows"] == 300

    dict_out = tmp_path / "dict.json"
    model_out = tmp_path / "model.pt"
    summary_save = pipeline.run_training_pipeline(
        dict_path=dict_out,
        model_path=model_out,
        epochs=1,
        save=True,
        limit=300,
    )
    assert summary_save["saved"] is True
    assert dict_out.is_file()
    assert model_out.is_file()


def test_cli_entrypoints_and_artifacts_unchanged(
    capsys: pytest.CaptureFixture[str],
):
    """CLI `main()` and subprocess modes run cleanly without mutating artifacts."""
    artifact_paths = (config.DEFAULT_DATA_PATH, config.DICT_PATH, config.MODEL_PATH)
    before_hashes = {
        p.name: _sha256(p)
        for p in artifact_paths
    }

    pipeline.main(["--text", "قفا نبك من ذكرى حبيب ومنزل"])
    out_text = capsys.readouterr().out
    assert "Diacritized:" in out_text
    assert "Sequence   :" in out_text

    pipeline.main(["--eval", "--limit", "50"])
    out_eval = capsys.readouterr().out
    assert "=== Evaluation Report ===" in out_eval

    pipeline.main(["--train", "--limit", "200", "--epochs", "1", "--no-save"])
    out_train = capsys.readouterr().out
    assert "Training finished" in out_train
    assert "saved=False" in out_train

    evaluation.main(["--limit", "50"])
    out_eval_cli = capsys.readouterr().out
    assert "[Model & Prosody]" in out_eval_cli

    # Subprocess check for both package (`python -m`) and script execution from repo root.
    for cmd in (
        [sys.executable, "-m", "Second_Phase.Layla.pipeline", "--text", "قفا نبك"],
        [sys.executable, str(LAYLA_DIR / "pipeline.py"), "--text", "قفا نبك"],
    ):
        proc = subprocess.run(
            cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr
        assert "Sequence   :" in proc.stdout

    after_hashes = {
        p.name: _sha256(p)
        for p in artifact_paths
    }
    assert before_hashes == after_hashes
