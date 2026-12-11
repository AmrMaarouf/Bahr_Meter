import sys
import unittest
from pathlib import Path

import pandas as pd

_TESTS_DIR = Path(__file__).resolve().parent
_TTS_SRC = _TESTS_DIR.parent / "src"
_REPO_ROOT = _TESTS_DIR.parents[2]
_SALAH_DIR = _REPO_ROOT / "Second_Phase" / "ASR" / "Salah"

for _p in (str(_TTS_SRC), str(_SALAH_DIR), str(_REPO_ROOT / "Second_Phase" / "ASR")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import Grounding  # noqa: E402
import build_training_dataset as btd  # noqa: E402
import rules  # noqa: E402


class TestBuildTrainingDataset(unittest.TestCase):
    def test_salah_old_build_removed(self):
        self.assertFalse((_SALAH_DIR / "run_build.py").exists())
        self.assertFalse(hasattr(rules, "build_dataset"))
        self.assertFalse(hasattr(rules, "ML_OUTPUT_PATH"))

    def test_six_columns_strict_threshold_and_alignment(self):
        nl = pd.DataFrame([
            {
                "shatr_1": "فِي القَلبِ شَوقٌ لا يَغِيبُ",
                "shatr_2": "وَالحُبُّ فِيهَا كَالسَّمَاءِ",
                "eff_cov1": 0.92,
                "eff_cov2": 0.90,
                "all_words_marked1": True,
                "all_words_marked2": True,
            },
            {
                # Exactly 0.85 -> must be EXCLUDED because requirement is strictly > 0.85
                "shatr_1": "لَمْ أَدْرِ مَا الخَبَرُ اليَقِينُ",
                "shatr_2": "فِي كُلِّ أَرْضٍ بِالغَرَامِ",
                "eff_cov1": 0.85,
                "eff_cov2": 0.95,
                "all_words_marked1": True,
                "all_words_marked2": True,
            },
        ])
        lk = pd.DataFrame([
            {
                "shatr_1": "عِشْ لِلْحِمَى وَانْبُتْ نَبَاتًا",
                "shatr_2": "وَانْبُغْ وَكُنْ زَيْنَ العُلَى",
                "eff_cov1": 0.89,
                "eff_cov2": 1.00,
                "all_words_marked1": True,
                "all_words_marked2": True,
            },
            {
                # Duplicate of first nl row after diacritic stripping -> must deduplicate
                "shatr_1": "فِي القَلْبِ شَوْقٌ لا يَغِيبُ",
                "shatr_2": "وَالحُبُّ فِيهَا كَالسَّمَاءِ",
                "eff_cov1": 0.95,
                "eff_cov2": 0.95,
                "all_words_marked1": True,
                "all_words_marked2": True,
            },
        ])

        out_df, stats = btd.build_training_dataframe(nl, lk, min_cov=0.85)
        self.assertEqual(list(out_df.columns), btd.OUTPUT_COLUMNS)
        self.assertEqual(len(out_df.columns), 6)
        self.assertEqual(len(out_df), 2)
        self.assertEqual(stats["skipped_duplicate"], 1)

        for _, row in out_df.iterrows():
            for half in ("1", "2"):
                plain = row[f"shatr_{half}_plain"]
                salah = row[f"shatr_{half}_salah"]
                target = row[f"shatr_{half}_target"]
                self.assertEqual(Grounding.strip_diacritics(salah), plain)
                self.assertEqual(Grounding.strip_diacritics(target), plain)

        # Verify rules + syntactic I'rab applied in Salah columns
        self.assertIn("الْقَلبِ", out_df.iloc[0]["shatr_1_salah"])
        self.assertIn("فِيهَا", out_df.iloc[0]["shatr_2_salah"])


if __name__ == "__main__":
    unittest.main()
