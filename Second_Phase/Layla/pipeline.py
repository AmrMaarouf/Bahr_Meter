"""
pipeline.py
-----------
End-to-end prosodic scansion pipeline connecting:
  raw text -> deterministic orthographic rules -> dictionary lookup
  -> BiLSTM diacritizer -> arudi phonetic transcription -> binary 1/0 sequence
  -> prosodic checks.
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

try:
    from . import arudi, config, data, evaluation, ml, rules, sequence, train
except ImportError:
    import arudi
    import config
    import data
    import evaluation
    import ml
    import rules
    import sequence
    import train

# ------------------------------------------------------------------ Inference Result & Pipeline

# Matches diacritic marks that appear at the start of a string or immediately after whitespace.
_STRAY_TASHKEEL = re.compile(r"(^|\s)[\u064B-\u0652\u0670]+")

# Maps Salah's live rule/I'rab state names (`prepare_shatr_with_irab`) to Layla state flags.
SALAH_STATE_MAP: dict[str, str] = {
    "done": "D",
    "partial": "P",
    "predict": "U",
}


@dataclass
class ShatrResult:
    """Structured output of end-to-end prosodic inference on a single shatr."""

    text: str
    known: str
    state: str
    diacritized: str
    arudi: str
    sequence: str
    problems: list[str]
    word_bits: list[tuple[str, str]] | None = None


class ProsodyPipeline:
    """End-to-end Arabic poetry diacritization and arudi scansion pipeline."""

    def __init__(
        self,
        model: ml.DiacModel,
        char2id: dict[str, int],
        label2id: dict[str, int],
        dictionary: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.char2id = char2id
        self.label2id = label2id
        self.id2label = {i: m for m, i in label2id.items()}
        self.dictionary: dict[str, str] = dictionary if dictionary is not None else {}

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path | None = None,
        dict_path: str | Path | None = None,
        device: str | None = None,
    ) -> "ProsodyPipeline":
        """Load the trained `DiacModel` checkpoint and word dictionary from disk."""
        resolved_device = device if device is not None else train.get_device()
        model, char2id, label2id = ml.load_checkpoint(model_path, device=resolved_device)

        resolved_dict = Path(dict_path) if dict_path is not None else config.DICT_PATH
        if dict_path is not None or resolved_dict.is_file():
            dictionary = data.load_dictionary(resolved_dict)
        else:
            dictionary = {}
        return cls(model, char2id, label2id, dictionary=dictionary)

    def prepare_inputs(
        self,
        text: str,
        known: str | None = None,
        state: str | None = None,
        apply_dict: bool = True,
        apply_rules: bool = True,
    ) -> tuple[str, str, str]:
        """
        Normalize raw text or validate pre-annotated `(text, known, state)` inputs.

        When `known` and `state` are both `None`, any stray diacritics not
        attached to a non-whitespace character are stripped, `text` is stripped
        of all `TASHKEEL` marks, user-provided marks on non-whitespace letters are
        kept in `known` as `'P'` (partial), bare non-whitespace letters become
        `'U'` (unknown), and whitespace becomes `'D'` (decided). When
        `apply_rules=True`, deterministic orthographic and closed-class rules
        are applied before dictionary lookup (`apply_dict=True`).
        """
        if (known is None) != (state is None):
            raise ValueError(
                "Both `known` and `state` must be provided together, or both omitted."
            )

        if known is None and state is None:
            if text == "":
                return "", "", ""

            # Ensure whitespace never carries diacritics before clustering.
            sanitized = _STRAY_TASHKEEL.sub(r"\1", text)
            plain_text = rules.TASHKEEL.sub("", sanitized)
            known_str = sanitized

            state_chars: list[str] = []
            for ch, marks in rules.clusters(known_str):
                if ch.isspace():
                    state_chars.append("D")
                elif marks != "":
                    state_chars.append("P")
                else:
                    state_chars.append("U")
            state_str = "".join(state_chars)

            if apply_rules and plain_text != "":
                known_str, state_str = rules.apply_orthographic_rules(
                    plain_text, known_str, state_str
                )
        else:
            assert known is not None and state is not None
            ml._validate_row_alignment(text, known, state)
            plain_text = text
            known_str = known
            state_str = state

        if apply_dict and self.dictionary and plain_text != "":
            known_str, state_str = rules.apply_dictionary(
                plain_text, known_str, state_str, self.dictionary
            )
        return plain_text, known_str, state_str

    def predict(
        self,
        text: str,
        known: str | None = None,
        state: str | None = None,
        *,
        apply_dict: bool = True,
        apply_rules: bool = True,
        constrain_partial: bool = True,
        force_start: bool = True,
        **arudi_kwargs,
    ) -> ShatrResult:
        """Run full diacritization, arudi transcription, and 1/0 scansion on one shatr."""
        clean_text, prepared_known, prepared_state = self.prepare_inputs(
            text, known, state, apply_dict=apply_dict, apply_rules=apply_rules
        )
        diacritized = ml.predict_row(
            self.model,
            clean_text,
            prepared_known,
            prepared_state,
            self.char2id,
            self.label2id,
            id2label=self.id2label,
            constrain_partial=constrain_partial,
        )
        arudi_text = arudi.to_arudi(diacritized, **arudi_kwargs)
        seq = sequence.to_sequence(arudi_text, force_start=force_start)
        probs = sequence.problems(seq)
        word_bits = sequence.shatr_to_word_bits(
            diacritized, force_start=force_start, **arudi_kwargs
        )
        return ShatrResult(
            text=clean_text,
            known=prepared_known,
            state=prepared_state,
            diacritized=diacritized,
            arudi=arudi_text,
            sequence=seq,
            problems=probs,
            word_bits=word_bits,
        )

    def predict_from_salah(
        self,
        salah_result: dict[str, list[str]],
        *,
        apply_dict: bool = True,
        constrain_partial: bool = True,
        force_start: bool = True,
        **arudi_kwargs,
    ) -> ShatrResult:
        """
        Run end-to-end scansion directly on a live Salah rule/I'rab result dict.

        Accepts the dictionary returned by `irab_analyzer.prepare_shatr_with_irab`
        (keys `"letters"`, `"marks"`, and `"state"` with values `"done"`,
        `"partial"`, `"predict"`) and preserves exact rule states without
        approximating them from rendered text.

        Raises:
            ValueError: If required keys are missing, lengths mismatch, or an
                unknown state label is encountered.
        """
        for key in ("letters", "marks", "state"):
            if key not in salah_result:
                raise ValueError(f"Salah result dict must contain key {key!r}.")

        letters = salah_result["letters"]
        marks = salah_result["marks"]
        raw_states = salah_result["state"]
        if not (len(letters) == len(marks) == len(raw_states)):
            raise ValueError(
                "Aligned lengths required for Salah 'letters', 'marks', and 'state'; "
                f"got {len(letters)}, {len(marks)}, {len(raw_states)}."
            )

        state_chars: list[str] = []
        for s in raw_states:
            if s not in SALAH_STATE_MAP:
                raise ValueError(f"Unknown Salah state label {s!r}.")
            state_chars.append(SALAH_STATE_MAP[s])

        plain_text = "".join(letters)
        known_text = "".join(ch + mk for ch, mk in zip(letters, marks))
        state_str = "".join(state_chars)
        return self.predict(
            plain_text,
            known_text,
            state_str,
            apply_dict=apply_dict,
            constrain_partial=constrain_partial,
            force_start=force_start,
            **arudi_kwargs,
        )

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        *,
        apply_dict: bool = True,
        apply_rules: bool = True,
        batch_size: int = config.BATCH_SIZE,
        constrain_partial: bool = True,
        force_start: bool = True,
        **arudi_kwargs,
    ) -> pd.DataFrame:
        """
        Run batched prosodic scansion over a DataFrame.

        Accepts a DataFrame with `"text"` only or with `("text", "known", "state")`.
        Returns a copy of `df` augmented with `"diacritized"`, `"arudi"`,
        `"sequence"`, and `"problems"`.
        """
        if "text" not in df.columns:
            raise ValueError("DataFrame must contain a 'text' column.")
        has_known = "known" in df.columns
        has_state = "state" in df.columns
        if has_known != has_state:
            raise ValueError(
                "DataFrame must include both 'known' and 'state' columns, or neither."
            )

        out_df = df.copy()
        if out_df.empty:
            out_df["diacritized"] = []
            out_df["arudi"] = []
            out_df["sequence"] = []
            out_df["problems"] = []
            return out_df

        if has_known and has_state:
            prepared = [
                self.prepare_inputs(t, k, s, apply_dict=apply_dict)
                for t, k, s in zip(out_df["text"], out_df["known"], out_df["state"])
            ]
        else:
            prepared = [
                self.prepare_inputs(
                    t, apply_dict=apply_dict, apply_rules=apply_rules
                )
                for t in out_df["text"]
            ]

        diac_list = ml.predict_batch(
            self.model,
            prepared,
            self.char2id,
            self.label2id,
            batch_size=batch_size,
            constrain_partial=constrain_partial,
        )
        arudi_list = [arudi.to_arudi(d, **arudi_kwargs) for d in diac_list]
        seq_list = [
            sequence.to_sequence(a, force_start=force_start) for a in arudi_list
        ]
        prob_list = [sequence.problems(seq) for seq in seq_list]

        out_df["diacritized"] = diac_list
        out_df["arudi"] = arudi_list
        out_df["sequence"] = seq_list
        out_df["problems"] = prob_list
        return out_df


# ------------------------------------------------------------------ End-to-End Training Workflow


def run_training_pipeline(
    data_path: str | Path | None = None,
    *,
    dict_path: str | Path | None = None,
    model_path: str | Path | None = None,
    epochs: int | None = None,
    save: bool = True,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.SEED,
    limit: int | None = None,
) -> dict[str, object]:
    """
    Execute the full training and held-out evaluation workflow.

    Loads `ml_rows.parquet` (optionally limited for smoke tests), splits by
    verse, builds the stem dictionary strictly on the training split, applies it
    to train/test splits, trains `DiacModel`, and evaluates on the held-out test
    split. When `save=False`, neither `dictionary.json` nor `model.pt` is saved.
    """
    df = data.load_dataset(data_path)
    if limit is not None:
        df = df.head(limit)

    train_df, test_df = data.split_by_verse(df, test_ratio=test_ratio, seed=seed)
    dictionary = data.build_dictionary(train_df)
    if save:
        data.save_dictionary(dictionary, dict_path)

    train_dict = rules.apply_dictionary_df(train_df, dictionary)
    test_dict = rules.apply_dictionary_df(test_df, dictionary)

    model, char2id, label2id = train.train(
        train_dict, epochs=epochs, model_path=model_path, save=save
    )

    dict_metrics = evaluation.evaluate_dictionary(dictionary, test_df)
    model_metrics = evaluation.evaluate_model(model, test_dict, char2id, label2id)

    return {
        "n_train_rows": len(train_dict),
        "n_test_rows": len(test_dict),
        "dict_size": len(dictionary),
        "saved": save,
        "dictionary": dict_metrics,
        "model": model_metrics,
    }


# ------------------------------------------------------------------ CLI Entrypoint


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint supporting single-shatr inference, evaluation, and training."""
    parser = argparse.ArgumentParser(
        description="End-to-end Layla diacritization and arudi prosody pipeline."
    )
    parser.add_argument("--text", type=str, default=None, help="Single Arabic shatr to analyze.")
    parser.add_argument("--eval", action="store_true", help="Run evaluation on held-out test split.")
    parser.add_argument("--train", action="store_true", help="Run full training + evaluation workflow.")
    parser.add_argument("--limit", type=int, default=None, help="Limit dataset/test rows.")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs override.")
    parser.add_argument("--no-save", action="store_true", help="Do not save dictionary or model.")
    parser.add_argument("--no-dict", action="store_true", help="Skip dictionary lookup during inference/eval.")
    parser.add_argument(
        "--no-rules",
        action="store_true",
        help="Skip deterministic orthographic rules on raw text input.",
    )
    parser.add_argument("--model", type=str, default=None, help="Path to model.pt checkpoint.")
    parser.add_argument("--dict", type=str, default=None, help="Path to dictionary.json.")
    parser.add_argument("--data", type=str, default=None, help="Path to ml_rows.parquet.")
    args = parser.parse_args(argv)

    if args.text is not None:
        pipe = ProsodyPipeline.from_pretrained(
            model_path=args.model, dict_path=args.dict
        )
        res = pipe.predict(
            args.text, apply_dict=not args.no_dict, apply_rules=not args.no_rules
        )
        print(f"Input      : {res.text}")
        print(f"Diacritized: {res.diacritized}")
        print(f"Arudi      : {res.arudi}")
        print(f"Sequence   : {res.sequence}")
        print(f"Problems   : {res.problems}")
        return

    if args.train:
        summary = run_training_pipeline(
            data_path=args.data,
            dict_path=args.dict,
            model_path=args.model,
            epochs=args.epochs,
            save=not args.no_save,
            limit=args.limit,
        )
        m = summary["model"]  # type: ignore[index]
        print(
            f"Training finished | train={summary['n_train_rows']} "
            f"| test={summary['n_test_rows']} | dict_size={summary['dict_size']} "
            f"| saved={summary['saved']}"
        )
        print(
            f"Test metrics | open_acc={m['open_accuracy']:.1%} "
            f"| char_acc={m['char_accuracy']:.1%} | DER={m['der']:.1%} "
            f"| seq_acc={m['sequence_accuracy']:.1%} | problem_rate={m['problem_rate']:.1%}"
        )
        return

    if args.eval:
        df = data.load_dataset(args.data) if args.data is not None else None
        report = evaluation.evaluate_end_to_end(
            df=df,
            model_path=args.model,
            dict_path=args.dict,
            apply_dict=not args.no_dict,
            limit=args.limit,
        )
        print(evaluation.format_report(report))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
