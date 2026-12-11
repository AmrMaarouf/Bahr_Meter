"""Central configuration for paths, dictionary thresholds, model architecture, and training."""

from pathlib import Path

# ------------------------------------------------------------------ File paths
BASE_DIR = Path(__file__).resolve().parent
ML_ROWS_PATH = BASE_DIR / "ml_rows.parquet"
# Regenerate via: python Second_Phase/Amr/build_training_dataset.py
TRAINING_DATASET_PATH = BASE_DIR.parent.parent / "Final_Data" / "training_dataset.parquet"
# Prefer Amr's 6-column training dataset when present; fall back to local ml_rows.parquet.
DEFAULT_DATA_PATH = (
    TRAINING_DATASET_PATH if TRAINING_DATASET_PATH.is_file() else ML_ROWS_PATH
)
DICT_PATH = BASE_DIR / "dictionary.json"
MODEL_PATH = BASE_DIR / "model.pt"

# ------------------------------------------------------------------ Data & dictionary
TEST_RATIO = 0.1      # default fraction of verses held out for testing
MIN_FREQ = 2          # minimum occurrences in train split to include a word in the dictionary
MIN_CONFIDENCE = 0.9  # minimum majority-stem agreement required for dictionary inclusion

# ------------------------------------------------------------------ Model architecture
CHAR_DIM = 96         # embedding size for base Arabic characters
STATE_DIM = 8         # embedding size for D / P / U rule-state flags
KNOWN_DIM = 16        # embedding size for known rule-assigned diacritic marks
POS_DIM = 8           # embedding size for word-boundary position flags (start/mid/end/single/space)
HIDDEN = 256          # BiLSTM hidden size per direction (output dim is 2 * HIDDEN)
LAYERS = 2            # number of stacked BiLSTM layers
DROPOUT = 0.35        # dropout regularization between LSTM layers and before output projection

# ------------------------------------------------------------------ Training & splitting
SEED = 42
VAL_RATIO = 0.1       # fraction of training verses held out for early-stopping validation
BATCH_SIZE = 64
LR = 1e-3             # initial AdamW learning rate
WEIGHT_DECAY = 1e-4   # decoupled weight decay regularization for AdamW
LR_FACTOR = 0.5       # factor to multiply LR by when validation accuracy plateaus
LR_PATIENCE = 2       # epochs without val improvement before reducing LR
EPOCHS = 30           # maximum training epochs
PATIENCE = 5          # early-stopping patience in epochs without validation improvement
CLIP = 1.0            # gradient norm clipping threshold
