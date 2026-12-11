"""
ml.py
-----
Character-level BiLSTM tagger that predicts diacritics for letters left open
by deterministic rules (`'P'` = partial, `'U'` = unknown), while preserving
decided (`'D'`) rule marks.
"""

import pickle
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

try:
    from . import config
    from .rules import clusters
except ImportError:
    import config
    from rules import clusters

# ------------------------------------------------------------------ Special IDs & Label Canonicalization

PAD, UNK = 0, 1                          # special char ids
STATE_IDS = {"D": 1, "P": 2, "U": 3}     # 0 is reserved for padding
IGNORE = -100                            # label value the loss function skips


def canon(marks: str) -> str:
    """Sort the marks of one letter so equivalent mark orders share one label."""
    return "".join(sorted(marks))


def row_marks(diacritized: str) -> list[str]:
    """Return one canonical mark string per base letter of a diacritized text."""
    return [canon(m) for _, m in clusters(diacritized)]


# ------------------------------------------------------------------ Vocabularies, Dataset & Collation


def build_vocabs(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    """Build character and canonical label vocabularies from the training split only."""
    chars = sorted({c for t in train_df["text"] for c in t})
    char2id = {c: i + 2 for i, c in enumerate(chars)}   # 0=PAD, 1=UNK
    char2id["<pad>"], char2id["<unk>"] = PAD, UNK

    labels = {""}                                       # "" means "no mark"
    for t in train_df["target"]:
        labels.update(row_marks(t))
    ordered_labels = [""] + sorted(labels - {""})       # "" gets id 0
    label2id = {m: i for i, m in enumerate(ordered_labels)}
    return char2id, label2id


def _validate_row_alignment(
    text: str,
    known: str,
    state: str,
    target: str | None = None,
) -> tuple[list[str], list[str] | None]:
    """
    Verify character-for-character alignment across text, state, known, and target.

    Returns:
        Tuple `(known_marks, target_marks)` where `target_marks` is `None` when
        `target` is omitted.

    Raises:
        ValueError: If any sequence length mismatches `len(text)`.
    """
    known_m = row_marks(known)
    target_m = row_marks(target) if target is not None else None

    if len(text) != len(state) or len(text) != len(known_m):
        raise ValueError(
            "Aligned lengths required for text, state, and row_marks(known); "
            f"got len(text)={len(text)}, len(state)={len(state)}, "
            f"len(row_marks(known))={len(known_m)}"
        )
    if target_m is not None and len(text) != len(target_m):
        raise ValueError(
            "Aligned length required for row_marks(target); "
            f"got len(text)={len(text)}, len(row_marks(target))={len(target_m)}"
        )
    return known_m, target_m


class DiacDataset(Dataset):
    """Turn each dataset row into long tensors: chars, state, rule marks, and target labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        char2id: dict[str, int],
        label2id: dict[str, int],
    ) -> None:
        self.rows: list[tuple[str, str, str, str]] = []
        for text, known, state, target in zip(
            df["text"], df["known"], df["state"], df["target"]
        ):
            _validate_row_alignment(text, known, state, target)
            self.rows.append((text, known, state, target))
        self.char2id = char2id
        self.label2id = label2id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self, i: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        text, known, state, target = self.rows[i]
        known_m, target_m = _validate_row_alignment(text, known, state, target)
        assert target_m is not None

        chars = [self.char2id.get(c, UNK) for c in text]
        states = [STATE_IDS[s] for s in state]
        # Marks already decided by rules; unseen combinations fall back to "no mark".
        known_ids = [self.label2id.get(m, 0) for m in known_m]
        # Compute loss only on open positions: 'D' positions are certain, so they get IGNORE.
        labels = [
            IGNORE if s == "D" else self.label2id.get(m, IGNORE)
            for s, m in zip(state, target_m)
        ]
        return (
            torch.tensor(chars, dtype=torch.long),
            torch.tensor(states, dtype=torch.long),
            torch.tensor(known_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


def collate(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad every sequence in a batch to the maximum length in the batch."""
    chars, states, known, labels = zip(*batch)
    return (
        pad_sequence(chars, batch_first=True, padding_value=PAD),
        pad_sequence(states, batch_first=True, padding_value=0),
        pad_sequence(known, batch_first=True, padding_value=0),
        pad_sequence(labels, batch_first=True, padding_value=IGNORE),
    )


# ------------------------------------------------------------------ BiLSTM Architecture


class DiacModel(nn.Module):
    """
    BiLSTM tagger conditioned on base character, rule state, known marks, and
    word-boundary position (start / middle / end / single-letter / space).
    """

    def __init__(self, n_chars: int, n_labels: int, space_id: int = -1) -> None:
        super().__init__()
        self.space_id = space_id
        self.char_emb = nn.Embedding(n_chars, config.CHAR_DIM, padding_idx=PAD)
        self.state_emb = nn.Embedding(4, config.STATE_DIM, padding_idx=0)
        self.known_emb = nn.Embedding(n_labels, config.KNOWN_DIM)
        # 0=PAD, 1=space, 2=single-letter word, 3=word start, 4=word middle, 5=word end
        self.pos_emb = nn.Embedding(6, config.POS_DIM, padding_idx=0)
        in_dim = config.CHAR_DIM + config.STATE_DIM + config.KNOWN_DIM + config.POS_DIM
        # PyTorch warns when dropout > 0 is passed to a single-layer LSTM.
        lstm_dropout = config.DROPOUT if config.LAYERS > 1 else 0.0
        self.lstm = nn.LSTM(
            in_dim,
            config.HIDDEN,
            num_layers=config.LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.drop = nn.Dropout(config.DROPOUT)
        self.out = nn.Linear(2 * config.HIDDEN, n_labels)

    def _word_pos_ids(self, chars: torch.Tensor) -> torch.Tensor:
        """Compute word-boundary position IDs directly from padded `chars`."""
        is_pad = chars == PAD
        if self.space_id >= 0:
            is_space = chars == self.space_id
        else:
            is_space = torch.zeros_like(is_pad)
        is_word = ~is_pad & ~is_space
        prev_word = F.pad(is_word[:, :-1], (1, 0), value=False)
        next_word = F.pad(is_word[:, 1:], (0, 1), value=False)

        pos = torch.zeros_like(chars)
        pos = torch.where(is_space, torch.ones_like(pos), pos)
        pos = torch.where(is_word & ~prev_word & ~next_word, torch.full_like(pos, 2), pos)
        pos = torch.where(is_word & ~prev_word & next_word, torch.full_like(pos, 3), pos)
        pos = torch.where(is_word & prev_word & next_word, torch.full_like(pos, 4), pos)
        pos = torch.where(is_word & prev_word & ~next_word, torch.full_like(pos, 5), pos)
        return pos

    def forward(
        self, chars: torch.Tensor, states: torch.Tensor, known: torch.Tensor
    ) -> torch.Tensor:
        """Return unnormalized logits of shape `(batch, length, n_labels)`."""
        pos = self._word_pos_ids(chars)
        x = torch.cat(
            [
                self.char_emb(chars),
                self.state_emb(states),
                self.known_emb(known),
                self.pos_emb(pos),
            ],
            dim=-1,
        )
        h, _ = self.lstm(x)
        return self.out(self.drop(h))


# ------------------------------------------------------------------ Inference & Checkpoint Loading


def _build_partial_masks(
    id2label: dict[int, str],
) -> tuple[dict[str, list[int]], int]:
    """Precompute label IDs sorted by superset compatibility for fast `'P'` decoding."""
    n_labels = len(id2label)
    label_sets = {lid: set(mark) for lid, mark in id2label.items()}
    cache: dict[str, list[int]] = {}
    for mark in id2label.values():
        if mark and mark not in cache:
            req = set(mark)
            cache[mark] = [lid for lid, lset in label_sets.items() if req <= lset]
    return cache, n_labels


def _select_mark(
    pos_logits: torch.Tensor,
    s: str,
    km: str,
    id2label: dict[int, str],
    constrain_partial: bool,
    partial_candidates: dict[str, list[int]] | None = None,
) -> str:
    """Decode one letter's mark from its state, known mark, and model logits."""
    if s == "D":
        return km  # deterministic rule/dictionary marks always take precedence

    if constrain_partial and s == "P" and km != "":
        if partial_candidates is not None and km in partial_candidates:
            valid_ids = partial_candidates[km]
        else:
            req = set(km)
            valid_ids = [lid for lid, m in id2label.items() if req <= set(m)]
        if valid_ids:
            best_idx = int(torch.argmax(pos_logits[valid_ids]).item())
            return id2label[valid_ids[best_idx]]

    return id2label[int(torch.argmax(pos_logits).item())]


@torch.no_grad()
def predict_row(
    model: DiacModel,
    text: str,
    known: str,
    state: str,
    char2id: dict[str, int],
    label2id: dict[str, int],
    *,
    id2label: dict[int, str] | None = None,
    constrain_partial: bool = True,
) -> str:
    """
    Predict diacritics for a single shatr.

    Uses `known` marks directly at `'D'` positions, restricts `'P'` positions
    with non-empty known marks to compatible superset labels when
    `constrain_partial=True`, and uses unconstrained argmax otherwise.
    """
    known_m, _ = _validate_row_alignment(text, known, state)
    if text == "":
        return ""

    model.eval()
    resolved_id2label = (
        id2label if id2label is not None else {i: m for m, i in label2id.items()}
    )
    device = next(model.parameters()).device

    chars = torch.tensor(
        [[char2id.get(c, UNK) for c in text]], dtype=torch.long, device=device
    )
    states = torch.tensor(
        [[STATE_IDS[s] for s in state]], dtype=torch.long, device=device
    )
    known_ids = torch.tensor(
        [[label2id.get(m, 0) for m in known_m]], dtype=torch.long, device=device
    )

    logits = model(chars, states, known_ids)[0].cpu()
    out = [
        ch + _select_mark(logits[idx], s, km, resolved_id2label, constrain_partial)
        for idx, (ch, s, km) in enumerate(zip(text, state, known_m))
    ]
    return "".join(out)


@torch.no_grad()
def predict_batch(
    model: DiacModel,
    rows: Sequence[tuple[str, str, str]],
    char2id: dict[str, int],
    label2id: dict[str, int],
    batch_size: int = config.BATCH_SIZE,
    constrain_partial: bool = True,
) -> list[str]:
    """
    Run batched GPU/CPU inference over `(text, known, state)` triples.

    Produces diacritized outputs identical to calling `predict_row` per row,
    while skipping empty strings cleanly so zero-length tensors never enter LSTM.
    """
    if not rows:
        return []

    validated: list[tuple[str, list[str], str]] = []
    non_empty_indices: list[int] = []
    outputs = [""] * len(rows)

    for idx, (text, known, state) in enumerate(rows):
        known_m, _ = _validate_row_alignment(text, known, state)
        validated.append((text, known_m, state))
        if text != "":
            non_empty_indices.append(idx)

    if not non_empty_indices:
        return outputs

    model.eval()
    id2label = {i: m for m, i in label2id.items()}
    partial_candidates, _ = _build_partial_masks(id2label)
    device = next(model.parameters()).device

    # Bucket non-empty rows by exact sequence length so zero padding enters the
    # bidirectional LSTM backward pass (guaranteeing exact parity with predict_row).
    length_buckets: dict[int, list[int]] = defaultdict(list)
    for idx in non_empty_indices:
        length_buckets[len(validated[idx][0])].append(idx)

    for bucket_indices in length_buckets.values():
        for start in range(0, len(bucket_indices), batch_size):
            chunk_indices = bucket_indices[start : start + batch_size]
            chars_batch = torch.tensor(
                [[char2id.get(c, UNK) for c in validated[i][0]] for i in chunk_indices],
                dtype=torch.long,
                device=device,
            )
            states_batch = torch.tensor(
                [[STATE_IDS[s] for s in validated[i][2]] for i in chunk_indices],
                dtype=torch.long,
                device=device,
            )
            known_batch = torch.tensor(
                [[label2id.get(m, 0) for m in validated[i][1]] for i in chunk_indices],
                dtype=torch.long,
                device=device,
            )

            logits_batch = model(chars_batch, states_batch, known_batch).cpu()
            for row_pos, orig_idx in enumerate(chunk_indices):
                text, known_m, state = validated[orig_idx]
                row_logits = logits_batch[row_pos]
                outputs[orig_idx] = "".join(
                    ch
                    + _select_mark(
                        row_logits[j],
                        s,
                        km,
                        id2label,
                        constrain_partial,
                        partial_candidates,
                    )
                    for j, (ch, s, km) in enumerate(zip(text, state, known_m))
                )

    return outputs


def load_checkpoint(
    path: str | Path | None = None,
    device: torch.device | str | None = None,
) -> tuple[DiacModel, dict[str, int], dict[str, int]]:
    """
    Load a saved `DiacModel` checkpoint and its vocabularies in evaluation mode.

    Args:
        path: Optional path to the `.pt` checkpoint. Defaults to `config.MODEL_PATH`.
        device: Target torch device (or string). Defaults to CUDA if available else CPU.

    Returns:
        Tuple `(model, char2id, label2id)` with `model` set to `.eval()`.
    """
    ckpt_path = Path(path) if path is not None else config.MODEL_PATH
    if device is None:
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    try:
        ckpt = torch.load(ckpt_path, map_location=target_device, weights_only=True)
    except (TypeError, pickle.UnpicklingError):
        ckpt = torch.load(ckpt_path, map_location=target_device, weights_only=False)

    char2id: dict[str, int] = ckpt["char2id"]
    label2id: dict[str, int] = ckpt["label2id"]
    model = DiacModel(
        len(char2id), len(label2id), space_id=char2id.get(" ", -1)
    ).to(target_device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, char2id, label2id
