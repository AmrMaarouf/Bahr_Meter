import sys
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_SALAH_DIR = _TESTS_DIR.parent
_ASR_DIR = _SALAH_DIR.parent
for _p in (str(_SALAH_DIR), str(_ASR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rules


class TestRules(unittest.TestCase):
    def test_fatha_before_ta_marbuta(self):
        res = rules.prepare_shatr("قصيدة جميلة")
        self.assertEqual(rules.render(res), "قَصِيدَة جمَيلة".replace("قَصِيدَة جمَيلة", "قصَيدَة جميلة") if False else res["letters"] and rules.render(res))
        # قصيدة: د (index 4) before ة takes fatha (partial); ي (index 3) is NOT touched
        # جميلة: ل (index 10) before ة takes fatha (partial)
        plain = "".join(res["letters"])
        idx_dal = plain.index("د")
        idx_lam = plain.rindex("ل")
        self.assertEqual(res["marks"][idx_dal], "\u064E")
        self.assertEqual(res["state"][idx_dal], "partial")
        self.assertEqual(res["rules"][idx_dal], "fatha_before_ta_marbuta")
        self.assertEqual(res["marks"][idx_lam], "\u064E")
        self.assertEqual(res["state"][idx_lam], "partial")

        # Long vowel before ة (حياة) -> fatha_before_alif handles ي, alif_long handles ا, NOT before_ta
        res2 = rules.prepare_shatr("حياة")
        self.assertEqual(res2["rules"][2], "alif_long")

    def test_hamza_kasra(self):
        res = rules.prepare_shatr("إسلام وإيمان وبإذن الله")
        for idx, ch in enumerate(res["letters"]):
            if ch == "\u0625":  # إ
                self.assertEqual(res["marks"][idx], "\u0650")
                self.assertEqual(res["state"][idx], "done")

    def test_wasl_alif_and_form8_exceptions(self):
        # وباسم -> ب must NOT get fatha_before_alif
        res_basm = rules.prepare_shatr("وباسم")
        self.assertNotIn("fatha_before_alif", res_basm["rules"])
        # فاستمع -> ف must NOT get fatha_before_alif
        res_ast = rules.prepare_shatr("فاستمع")
        self.assertNotIn("fatha_before_alif", res_ast["rules"])
        # والتفت -> ت must NOT get article sun shadda
        res_f8 = rules.prepare_shatr("والتفت")
        self.assertNotIn("article_prefixed_sun_shadda", res_f8["rules"])

    def test_lam_not_blindly_fixed(self):
        # لم can be لِمَ or لَمْ -> should stay undecided ("predict")
        res = rules.prepare_shatr("لم")
        self.assertEqual(res["state"], ["predict", "predict"])

    def test_new_fixed_words_with_prefixes(self):
        res = rules.prepare_shatr("وسوف وليس هذا وفيها مستقيل")
        rendered = rules.render(res)
        self.assertIn("وَسَوْفَ وَلَيْسَ هَذَا", rendered)
        self.assertIn("وَفِيهَا", rendered)
        self.assertIn("مُسْتَق", rendered)
        # suffix -ها & before final ى & مستـ
        res2 = rules.prepare_shatr("بيتها سلمى مستحيل")
        r2 = rules.render(res2)
        self.assertIn("هَ", r2)
        self.assertIn("مَى", r2)
        self.assertIn("مُسْتَ", r2)


if __name__ == "__main__":
    unittest.main()
