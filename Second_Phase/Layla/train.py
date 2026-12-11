"""
train.py
--------
Training loop and CLI entrypoint for the BiLSTM diacritics model (`DiacModel`).
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from . import config, data, rules
    from .data import split_by_verse
    from .ml import IGNORE, DiacDataset, DiacModel, build_vocabs, collate
except ImportError:
    import config
    import data
    import rules
    from data import split_by_verse
    from ml import IGNORE, DiacDataset, DiacModel, build_vocabs, collate


# ------------------------------------------------------------------ Device & Epoch Runner


def get_device() -> torch.device:
    """Use CUDA when available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """
    Run one pass over `loader` for training or validation.

    Trains the model when `optimizer` is provided, otherwise evaluates without
    tracking gradients. Returns `(average_loss, accuracy)` measured strictly on
    open (`'P'` / `'U'`) positions, or `(0.0, 0.0)` if zero open positions exist.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for chars, states, known, labels in loader:
            chars = chars.to(device)
            states = states.to(device)
            known = known.to(device)
            labels = labels.to(device)

            mask = labels != IGNORE          # open positions only
            n = int(mask.sum().item())
            if n == 0:                       # batch with nothing to learn: skip it
                continue

            logits = model(chars, states, known)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.CLIP)
                optimizer.step()

            total_loss += float(loss.item()) * n
            correct += int((logits.argmax(-1)[mask] == labels[mask]).sum().item())
            count += n

    if count == 0:
        return 0.0, 0.0
    return total_loss / count, correct / count


# ------------------------------------------------------------------ Training Loop


def train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    *,
    epochs: int | None = None,
    model_path: str | Path | None = None,
    save: bool = True,
) -> tuple[DiacModel, dict[str, int], dict[str, int]]:
    """
    Train `DiacModel` with early stopping and return `(model, char2id, label2id)`.

    If `val_df` is omitted, a validation subset is held out from `train_df` by
    verse (`config.VAL_RATIO`, `config.SEED`). The test set must never be passed
    into this function.
    """
    torch.manual_seed(config.SEED)
    device = get_device()

    if val_df is None:
        train_df, val_df = split_by_verse(
            train_df, test_ratio=config.VAL_RATIO, seed=config.SEED
        )

    char2id, label2id = build_vocabs(train_df)    # vocabularies from train part only
    train_loader = DataLoader(
        DiacDataset(train_df, char2id, label2id),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        DiacDataset(val_df, char2id, label2id),
        batch_size=config.BATCH_SIZE,
        collate_fn=collate,
    )

    model = DiacModel(
        len(char2id), len(label2id), space_id=char2id.get(" ", -1)
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.LR_FACTOR,
        patience=config.LR_PATIENCE,
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)

    max_epochs = config.EPOCHS if epochs is None else epochs
    # Always snapshot initial weights so best_state is valid even if val_acc is 0.0 or epochs == 0.
    best_acc = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, device, loss_fn, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, device, loss_fn)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:2d} | lr {current_lr:.1e} | train loss {tr_loss:.3f} acc {tr_acc:.1%} "
            f"| val loss {va_loss:.3f} acc {va_acc:.1%}"
        )
        scheduler.step(va_acc)

        if va_acc > best_acc:
            best_acc, bad_epochs = va_acc, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= config.PATIENCE:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    model.eval()

    if save:
        out_path = Path(model_path) if model_path is not None else config.MODEL_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": best_state, "char2id": char2id, "label2id": label2id},
            out_path,
        )

    return model, char2id, label2id


# ------------------------------------------------------------------ CLI Entrypoint


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for training `DiacModel` with strict train/test verse isolation."""
    parser = argparse.ArgumentParser(description="Train the Layla diacritics BiLSTM.")
    parser.add_argument("--data", type=str, default=None, help="Path to ml_rows.parquet.")
    parser.add_argument("--dict", type=str, default=None, help="Path to dictionary.json.")
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=None, help="Maximum training epochs.")
    parser.add_argument("--no-save", action="store_true", help="Do not write model checkpoint.")
    parser.add_argument(
        "--apply-dict",
        action="store_true",
        help="Build or load dictionary on train split and apply before training.",
    )
    args = parser.parse_args(argv)

    df = data.load_dataset(args.data)
    # Hold out the test split BEFORE building or applying any dictionary to prevent leakage.
    train_df, _test_df = split_by_verse(
        df, test_ratio=config.TEST_RATIO, seed=config.SEED
    )

    if args.apply_dict:
        dictionary = (
            data.load_dictionary(args.dict)
            if args.dict is not None
            else data.build_dictionary(train_df)
        )
        train_df = rules.apply_dictionary_df(train_df, dictionary)

    train(
        train_df,
        epochs=args.epochs,
        model_path=args.output,
        save=not args.no_save,
    )


if __name__ == "__main__":
    main()
