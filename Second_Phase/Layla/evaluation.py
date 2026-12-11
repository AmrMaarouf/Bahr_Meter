"""
evaluation.py
-------------
Evaluation suite for dictionary coverage/accuracy, majority baseline,
diacritization quality (open-position loss/accuracy, non-whitespace char
accuracy & DER, word accuracy, shatr accuracy), and prosodic sequence
validity (exact sequence match, problem rate, and optional classical meter
reference validity).
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch
from torch import nn

try:
    from . import config, data, ml, rules, sequence, train
except ImportError:
    import config
    import data
    import ml
    import rules
    import sequence
    import train

# ------------------------------------------------------------------ Dictionary & Baseline Evaluators

# Optional classical meter reference table (kept optional so Layla stays self-contained).
_TAFEELAH_PATH = config.BASE_DIR.parent.parent / "Final_Data" / "Ashaar_tafeelah_clean.parquet"


def _d_share(df: pd.DataFrame) -> float:
    """Return the fraction of characters in `df['state']` marked decided (`'D'`)."""
    if df.empty:
        return 0.0
    total_chars = sum(len(s) for s in df["state"])
    if total_chars == 0:
        return 0.0
    decided_chars = sum(s.count("D") for s in df["state"])
    return decided_chars / total_chars


def evaluate_dictionary(
    dictionary: dict[str, str], df: pd.DataFrame
) -> dict[str, float]:
    """
    Evaluate learned dictionary coverage and accuracy on a DataFrame.

    Args:
        dictionary: Mapping `{plain_word: diacritized_stem}`.
        df: DataFrame with `"text"`, `"known"`, `"state"`, and `"target"` columns.

    Returns:
        Dictionary of metrics: `n_words`, `coverage`, `stem_accuracy`,
        `full_word_accuracy`, `d_share_before`, and `d_share_after`.
    """
    if df.empty:
        return {
            "n_words": 0.0,
            "coverage": 0.0,
            "stem_accuracy": 0.0,
            "full_word_accuracy": 0.0,
            "d_share_before": 0.0,
            "d_share_after": 0.0,
        }

    n_words = 0
    hits = 0
    stem_correct = 0
    full_correct = 0

    for text, target in zip(df["text"], df["target"]):
        tw = text.split()
        dw = target.split()
        if len(tw) != len(dw):
            continue
        for plain_word, gold_word in zip(tw, dw):
            if len(plain_word) < 2:
                # Single-letter tokens have no stem and are excluded from dictionary learning.
                continue
            n_words += 1
            if plain_word in dictionary:
                hits += 1
                entry = dictionary[plain_word]
                if entry == rules.stem_of(gold_word):
                    stem_correct += 1
                if entry == gold_word:
                    full_correct += 1

    d_before = _d_share(df)
    d_after = _d_share(rules.apply_dictionary_df(df, dictionary))

    return {
        "n_words": float(n_words),
        "coverage": hits / n_words if n_words else 0.0,
        "stem_accuracy": stem_correct / hits if hits else 0.0,
        "full_word_accuracy": full_correct / hits if hits else 0.0,
        "d_share_before": d_before,
        "d_share_after": d_after,
    }


def majority_baseline(
    train_df: pd.DataFrame, eval_df: pd.DataFrame
) -> dict[str, object]:
    """
    Compute the most frequent open-position canonical mark on `train_df` and
    measure its accuracy on non-`'D'` positions in `eval_df`.
    """
    counts: Counter[str] = Counter()
    for state, target in zip(train_df["state"], train_df["target"]):
        target_marks = ml.row_marks(target)
        for s, m in zip(state, target_marks):
            if s != "D":
                counts[m] += 1

    if not counts:
        return {
            "label": "",
            "accuracy": 0.0,
            "n_train_open": 0,
            "n_eval_open": 0,
        }

    majority_label, _ = counts.most_common(1)[0]
    n_train_open = sum(counts.values())

    eval_total = 0
    eval_correct = 0
    for state, target in zip(eval_df["state"], eval_df["target"]):
        target_marks = ml.row_marks(target)
        for s, m in zip(state, target_marks):
            if s != "D":
                eval_total += 1
                if m == majority_label:
                    eval_correct += 1

    return {
        "label": majority_label,
        "accuracy": eval_correct / eval_total if eval_total else 0.0,
        "n_train_open": n_train_open,
        "n_eval_open": eval_total,
    }


# ------------------------------------------------------------------ Model & Prosody Evaluator


def _load_valid_meter_sequences() -> set[str] | None:
    """Load classical meter sequences if `Ashaar_tafeelah_clean.parquet` exists."""
    if not _TAFEELAH_PATH.is_file():
        return None
    tafeelah_df = pd.read_parquet(_TAFEELAH_PATH, columns=["sequence"])
    return set(tafeelah_df["sequence"].astype(str))


@torch.no_grad()
def evaluate_model(
    model: ml.DiacModel,
    df: pd.DataFrame,
    char2id: dict[str, int],
    label2id: dict[str, int],
    *,
    batch_size: int = config.BATCH_SIZE,
    device: torch.device | str | None = None,
    constrain_partial: bool = True,
) -> dict[str, float | None]:
    """
    Evaluate `DiacModel` on diacritization and prosodic sequence metrics.

    All character-level diacritic comparisons canonicalize mark order via
    `ml.canon` / `ml.row_marks` so equivalent mark orderings match cleanly, and
    `char_accuracy` / `der` exclude whitespace characters so spaces do not
    inflate character accuracy.
    """
    valid_meter_seqs = _load_valid_meter_sequences()

    if df.empty:
        return {
            "n_rows": 0.0,
            "open_loss": 0.0,
            "open_accuracy": 0.0,
            "char_accuracy": 0.0,
            "der": 0.0,
            "char_accuracy_al_norm": 0.0,
            "der_al_norm": 0.0,
            "word_accuracy": 0.0,
            "shatr_accuracy": 0.0,
            "sequence_accuracy": 0.0,
            "problem_rate": 0.0,
            "meter_valid_rate": 0.0 if valid_meter_seqs is not None else None,
        }

    target_device = (
        torch.device(device) if device is not None else next(model.parameters()).device
    )
    model = model.to(target_device)
    model.eval()

    id2label = {i: m for m, i in label2id.items()}
    partial_candidates, _ = ml._build_partial_masks(id2label)
    loss_fn = nn.CrossEntropyLoss(ignore_index=ml.IGNORE)

    rows = list(zip(df["text"], df["known"], df["state"], df["target"]))
    predictions = [""] * len(rows)
    non_empty_indices: list[int] = []
    parsed_rows: list[tuple[str, list[str], str, list[str]]] = []

    for idx, (text, known, state, target) in enumerate(rows):
        known_m, target_m = ml._validate_row_alignment(text, known, state, target)
        assert target_m is not None
        parsed_rows.append((text, known_m, state, target_m))
        if text != "":
            non_empty_indices.append(idx)

    total_loss = 0.0
    loss_count = 0

    # Bucket non-empty rows by exact sequence length so zero padding enters the
    # bidirectional LSTM backward pass (matching predict_row / predict_batch).
    length_buckets: dict[int, list[int]] = defaultdict(list)
    for idx in non_empty_indices:
        length_buckets[len(parsed_rows[idx][0])].append(idx)

    for bucket_indices in length_buckets.values():
        for start in range(0, len(bucket_indices), batch_size):
            chunk_indices = bucket_indices[start : start + batch_size]
            chars_batch = torch.tensor(
                [[char2id.get(c, ml.UNK) for c in parsed_rows[i][0]] for i in chunk_indices],
                dtype=torch.long,
                device=target_device,
            )
            states_batch = torch.tensor(
                [[ml.STATE_IDS[s] for s in parsed_rows[i][2]] for i in chunk_indices],
                dtype=torch.long,
                device=target_device,
            )
            known_batch = torch.tensor(
                [[label2id.get(m, 0) for m in parsed_rows[i][1]] for i in chunk_indices],
                dtype=torch.long,
                device=target_device,
            )
            labels_batch = torch.tensor(
                [
                    [
                        ml.IGNORE if s == "D" else label2id.get(m, ml.IGNORE)
                        for s, m in zip(parsed_rows[i][2], parsed_rows[i][3])
                    ]
                    for i in chunk_indices
                ],
                dtype=torch.long,
                device=target_device,
            )

            logits_batch = model(chars_batch, states_batch, known_batch)
            mask = labels_batch != ml.IGNORE
            n_open = int(mask.sum().item())
            if n_open > 0:
                loss = loss_fn(
                    logits_batch.reshape(-1, logits_batch.size(-1)),
                    labels_batch.reshape(-1),
                )
                total_loss += float(loss.item()) * n_open
                loss_count += n_open

            logits_cpu = logits_batch.cpu()
            for row_pos, orig_idx in enumerate(chunk_indices):
                text, known_m, state, _target_m = parsed_rows[orig_idx]
                row_logits = logits_cpu[row_pos]
                predictions[orig_idx] = "".join(
                    ch
                    + ml._select_mark(
                        row_logits[j],
                        s,
                        km,
                        id2label,
                        constrain_partial,
                        partial_candidates,
                    )
                    for j, (ch, s, km) in enumerate(zip(text, state, known_m))
                )

    open_correct = 0
    open_total = 0
    char_correct = 0
    char_correct_al_norm = 0
    char_total = 0
    word_correct = 0
    word_total = 0
    shatr_correct = 0
    seq_correct = 0
    problem_count = 0
    meter_valid_count = 0

    for idx, (text, _known_m, state, target_m) in enumerate(parsed_rows):
        pred = predictions[idx]
        target = rows[idx][3]
        pred_m = ml.row_marks(pred)

        for i, (ch, s, pm, tm) in enumerate(zip(text, state, pred_m, target_m)):
            if s != "D":
                open_total += 1
                if pm == tm:
                    open_correct += 1
            if not ch.isspace():
                char_total += 1
                if pm == tm:
                    char_correct += 1
                    char_correct_al_norm += 1
                elif (
                    ch == "ل"
                    and i > 0
                    and text[i - 1] == "ا"
                    and pm == "\u0652"
                    and tm == ""
                ):
                    # Optional sukun on definite-article lam ('الْ' vs 'ال') is
                    # prosodically identical and frequently omitted in Ashaar targets.
                    char_correct_al_norm += 1

        pred_words = pred.split()
        target_words = target.split()
        row_word_total = max(len(pred_words), len(target_words))
        word_total += row_word_total
        for pw, tw in zip(pred_words, target_words):
            if ml.row_marks(pw) == ml.row_marks(tw):
                word_correct += 1

        if pred_m == target_m:
            shatr_correct += 1

        pred_seq = sequence.shatr_to_sequence(pred)
        gold_seq = sequence.shatr_to_sequence(target)
        if pred_seq == gold_seq:
            seq_correct += 1
        if sequence.problems(pred_seq):
            problem_count += 1
        if valid_meter_seqs is not None and pred_seq in valid_meter_seqs:
            meter_valid_count += 1

    n_rows = len(rows)
    char_accuracy = char_correct / char_total if char_total else 0.0
    der = 1.0 - char_accuracy if char_total else 0.0
    char_accuracy_al_norm = char_correct_al_norm / char_total if char_total else 0.0
    der_al_norm = 1.0 - char_accuracy_al_norm if char_total else 0.0

    return {
        "n_rows": float(n_rows),
        "open_loss": total_loss / loss_count if loss_count else 0.0,
        "open_accuracy": open_correct / open_total if open_total else 0.0,
        "char_accuracy": char_accuracy,
        "der": der,
        "char_accuracy_al_norm": char_accuracy_al_norm,
        "der_al_norm": der_al_norm,
        "word_accuracy": word_correct / word_total if word_total else 0.0,
        "shatr_accuracy": shatr_correct / n_rows if n_rows else 0.0,
        "sequence_accuracy": seq_correct / n_rows if n_rows else 0.0,
        "problem_rate": problem_count / n_rows if n_rows else 0.0,
        "meter_valid_rate": (
            meter_valid_count / n_rows if (valid_meter_seqs is not None and n_rows) else (
                0.0 if valid_meter_seqs is not None else None
            )
        ),
    }


# ------------------------------------------------------------------ End-to-End Report & CLI


def evaluate_end_to_end(
    df: pd.DataFrame | None = None,
    *,
    model_path: str | Path | None = None,
    dict_path: str | Path | None = None,
    apply_dict: bool = True,
    limit: int | None = None,
    batch_size: int = config.BATCH_SIZE,
) -> dict[str, object]:
    """
    Run full evaluation on the held-out verse test split.

    Always splits the full dataset by verse before applying an optional `limit`
    to `test_df` so verse-level train/test isolation stays intact.
    """
    dataset = df if df is not None else data.load_dataset()
    train_df, test_df = data.split_by_verse(
        dataset, test_ratio=config.TEST_RATIO, seed=config.SEED
    )
    if limit is not None:
        test_df = test_df.head(limit)

    resolved_dict_path = Path(dict_path) if dict_path is not None else config.DICT_PATH
    if dict_path is not None or resolved_dict_path.is_file():
        dictionary = data.load_dictionary(resolved_dict_path)
    else:
        dictionary = {}

    model, char2id, label2id = ml.load_checkpoint(
        model_path, device=train.get_device()
    )

    dict_metrics = evaluate_dictionary(dictionary, test_df)
    if apply_dict and dictionary:
        train_eval = rules.apply_dictionary_df(train_df, dictionary)
        test_eval = rules.apply_dictionary_df(test_df, dictionary)
    else:
        train_eval = train_df
        test_eval = test_df

    baseline_metrics = majority_baseline(train_eval, test_eval)
    model_metrics = evaluate_model(
        model, test_eval, char2id, label2id, batch_size=batch_size
    )

    return {
        "n_train_rows": len(train_eval),
        "n_test_rows": len(test_eval),
        "apply_dict": apply_dict,
        "dictionary": dict_metrics,
        "baseline": baseline_metrics,
        "model": model_metrics,
    }


def format_report(report: dict[str, object]) -> str:
    """Format a structured evaluation report into a readable multi-line string."""
    d = report["dictionary"]  # type: ignore[index]
    b = report["baseline"]    # type: ignore[index]
    m = report["model"]       # type: ignore[index]

    lines = [
        "=== Evaluation Report ===",
        f"Rows: train={report['n_train_rows']} | test={report['n_test_rows']} "
        f"| apply_dict={report['apply_dict']}",
        "",
        "[Dictionary]",
        f"  words(len>=2)={int(d['n_words'])} | coverage={d['coverage']:.1%} "
        f"| stem_acc={d['stem_accuracy']:.1%} | full_word_acc={d['full_word_accuracy']:.1%}",
        f"  D-share: {d['d_share_before']:.1%} -> {d['d_share_after']:.1%}",
        "",
        "[Majority Baseline (open positions)]",
        f"  label={b['label']!r} | accuracy={b['accuracy']:.1%} "
        f"(train_open={b['n_train_open']}, eval_open={b['n_eval_open']})",
        "",
        "[Model & Prosody]",
        f"  open_loss={m['open_loss']:.4f} | open_acc={m['open_accuracy']:.1%}",
        f"  char_acc={m['char_accuracy']:.1%} | DER={m['der']:.1%} "
        f"(al-sukun norm: char_acc={m['char_accuracy_al_norm']:.1%}, DER={m['der_al_norm']:.1%})",
        f"  word_acc={m['word_accuracy']:.1%} | shatr_acc={m['shatr_accuracy']:.1%}",
        f"  sequence_acc={m['sequence_accuracy']:.1%} | problem_rate={m['problem_rate']:.1%}",
    ]
    if m.get("meter_valid_rate") is not None:
        lines.append(f"  meter_valid_rate={m['meter_valid_rate']:.1%}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for end-to-end model and dictionary evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Layla diacritization and prosody.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most N test rows.")
    parser.add_argument(
        "--no-dict",
        action="store_true",
        help="Skip applying dictionary.json before model evaluation.",
    )
    parser.add_argument("--model", type=str, default=None, help="Path to model.pt checkpoint.")
    parser.add_argument("--dict", type=str, default=None, help="Path to dictionary.json.")
    parser.add_argument("--data", type=str, default=None, help="Path to ml_rows.parquet.")
    args = parser.parse_args(argv)

    df = data.load_dataset(args.data) if args.data is not None else None
    report = evaluate_end_to_end(
        df=df,
        model_path=args.model,
        dict_path=args.dict,
        apply_dict=not args.no_dict,
        limit=args.limit,
    )
    print(format_report(report))


if __name__ == "__main__":
    main()
