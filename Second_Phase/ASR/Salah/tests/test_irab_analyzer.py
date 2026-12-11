import json
import sys
import tempfile
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_SALAH_DIR = _TESTS_DIR.parent
_ASR_DIR = _SALAH_DIR.parent
for _p in (str(_SALAH_DIR), str(_ASR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import irab_analyzer
import pipeline
import report_viewer
import rules


class _MissLookup:
    def find_verse(self, text, max_rows=5):
        return {
            "found": False,
            "decision": "none",
            "score": 45,
            "second_score": 0,
            "n_matches": 0,
            "meters": [],
            "meter_unique": False,
            "rows": [],
        }


class TestIrabAnalyzer(unittest.TestCase):
    def test_local_irab_preposition_definite_noun_mid_shatr(self):
        out = irab_analyzer.prepare_shatr_with_irab("في القلب شوق بالحب كالنور باق")
        plain = "".join(out["letters"])

        # القلب preceded by في -> final ب gets kasra (partial)
        idx_qalb_end = plain.index("القلب") + len("القلب") - 1
        self.assertEqual(out["marks"][idx_qalb_end], "\u0650")
        self.assertEqual(out["state"][idx_qalb_end], "partial")
        self.assertEqual(out["rules"][idx_qalb_end], "irab_prep_al_noun")

        # بالحب -> final ب gets kasra (partial)
        idx_hub_end = plain.index("بالحب") + len("بالحب") - 1
        self.assertEqual(out["marks"][idx_hub_end], "\u0650")
        self.assertEqual(out["rules"][idx_hub_end], "irab_pref_beh_al_noun")

        # كالنور -> final ر gets kasra (partial)
        idx_nor_end = plain.index("كالنور") + len("كالنور") - 1
        self.assertEqual(out["marks"][idx_nor_end], "\u0650")
        self.assertEqual(out["rules"][idx_nor_end], "irab_pref_kaf_al_noun")

        # Qafiya (last word of shatr) is left undecided to preserve possible taskeen
        out_last = irab_analyzer.prepare_shatr_with_irab("سرت في الظلام")
        self.assertEqual(out_last["state"][-1], "predict")

    def test_genitive_mudaf_nasb_and_inna_rules_no_llm(self):
        res = irab_analyzer.analyze_bayt_irab([
            "إن الحب نور في كل قلب",
            "لن يضيع الحق فيها بغير سبب",
        ])
        self.assertFalse(res["used_llm"])
        self.assertEqual(res["mode"], "rules_only")
        self.assertIsNone(res["error"])
        self.assertTrue(all(rules.check_row(r) for r in res["rows"]))

        # إن الحب -> ب gets fatha (partial) while حُ comes from rules/learned_words
        self.assertIn("الْحُبَ", res["shatrs"][0])
        # في كل -> كُلِّ
        self.assertIn("كُلِّ", res["shatrs"][0])
        # لن يضيع -> ع gets fatha
        self.assertIn("يضيعَ", res["shatrs"][1])
        # فيها و بغير -> فِيهَا و بِغَيْرِ
        self.assertIn("بِغَيْرِ", res["shatrs"][1])

    def test_pipeline_with_pure_rule_irab_and_report(self):
        lk = _MissLookup()

        def fake_cleanup(system, user):
            return json.dumps({"shatrs": ["إن العلم نور في القلب", "في كل بيت حبها"]}, ensure_ascii=False)

        out = pipeline.process_shatrs(
            ["إن العلم نور في القلب", "في كل بيت حبها"],
            lk,
            path="irab_rules_only.m4a",
            llm_call=fake_cleanup,
        )
        self.assertIsNotNone(out["irab"])
        self.assertFalse(out["irab"]["used_llm"])
        self.assertEqual(out["irab"]["mode"], "rules_only")
        self.assertGreater(out["irab"]["stats"]["total_decided"], 0)
        self.assertTrue(rules.check_row(out["rows"][0]))
        self.assertTrue(rules.check_row(out["rows"][1]))

        with tempfile.TemporaryDirectory() as tmp:
            html_path, _ = report_viewer.save_report([out], out_dir=tmp)
            html_txt = Path(html_path).read_text(encoding="utf-8")
            self.assertIn("إعراب نحوي بالقواعد فقط (دقة &gt; 95%، بدون LLM)", html_txt)
            self.assertIn("جدول الإعراب التفصيلي كلمة بكلمة", html_txt)
            self.assertIn("كُلِّ", html_txt)


if __name__ == "__main__":
    unittest.main()
