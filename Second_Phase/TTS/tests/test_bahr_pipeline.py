"""Unit tests for Amr's interactive Bahr_Meter orchestrator (`Second_Phase/Amr/bahr_pipeline.py`)."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
TTS_SRC = REPO_ROOT / "Second_Phase" / "TTS" / "src"
ROAA_SRC = REPO_ROOT / "Second_Phase" / "Roaa" / "src"

for _p in (str(TTS_SRC), str(ROAA_SRC), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bahr_pipeline  # noqa: E402
from data_loader import LookupDataBundle  # noqa: E402
from normalization import normalize_for_lookup  # noqa: E402


def _make_sample_bundle() -> LookupDataBundle:
    meters_guide_df = pd.DataFrame([
        (1, "Taweel", "الطويل"),
        (3, "Baseet", "البسيط"),
        (5, "Kamel", "الكامل"),
    ], columns=["meter_id", "meter_en", "meter_ar"])
    era_guide_df = pd.DataFrame([(0, "غير معروف"), (5, "العصر الجاهلي")], columns=["era_id", "era_ar"])
    theme_guide_df = pd.DataFrame([(0, "غير معروف"), (3, "قصيدة المعلقات")], columns=["theme_id", "theme_ar"])
    foot_bits_df = pd.DataFrame([
        ("فَعُولُنْ", "11010"),
        ("مَفَاعِيلُنْ", "1101010"),
        ("فَعُولُ", "1101"),
        ("مَفَاعِلُنْ", "110110"),
        ("مُتَفَاعِلُنْ", "1110110"),
        ("مُتَفَاعِلْ", "111010"),
        ("مُسْتَفْعِلُنْ", "1010110"),
        ("فَاعِلُنْ", "10110"),
    ], columns=["foot", "bits"])
    tafeelah_df = pd.DataFrame([
        {
            "sequence": "11010110101011010110110",
            "meter_id": [1],
            "feet": [["فَعُولُنْ", "مَفَاعِيلُنْ", "فَعُولُنْ", "مَفَاعِلُنْ"]],
            "n_feet": [4],
            "is_tam": [1],
        },
        {
            "sequence": "111011011101101110110",
            "meter_id": [5],
            "feet": [["مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ"]],
            "n_feet": [3],
            "is_tam": [1],
        },
        {
            "sequence": "11101101110110111010",
            "meter_id": [5],
            "feet": [["مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ", "مُتَفَاعِلْ"]],
            "n_feet": [3],
            "is_tam": [1],
        },
        {
            "sequence": "101011010110",
            "meter_id": [3, 5],
            "feet": [["مُسْتَفْعِلُنْ", "فَاعِلُنْ"], ["مُسْتَفْعِلُنْ", "فَاعِلُنْ"]],
            "n_feet": [2, 2],
            "is_tam": [0, 0],
        },
    ])
    ardui_df = pd.DataFrame([{"pattern": "11010110101011010110110"}])
    s1 = "أَفَاطِمَ مَهْلاً بَعْضَ هَذَا التَّدَلُّلِ"
    s2 = "وَإِنْ كُنْتِ قَدْ أَزْمَعْتِ صَرْمِي فَأَجْمِلِي"
    lookup_df = pd.DataFrame([{
        "poem_meter": 1,
        "shatr_1": s1,
        "shatr_2": s2,
        "shatr_1_clean": normalize_for_lookup(s1),
        "shatr_2_clean": normalize_for_lookup(s2),
        "poet_name": "امرؤ القيس",
        "era_id": 5,
        "theme_id": 3,
    }])
    return LookupDataBundle(
        lookup_df=lookup_df,
        tafeelah_df=tafeelah_df,
        ardui_df=ardui_df,
        foot_bits_df=foot_bits_df,
        meters_guide_df=meters_guide_df,
        era_guide_df=era_guide_df,
        theme_guide_df=theme_guide_df,
    )


class _FakeProsodyPipeline:
    """Deterministic fake Layla ProsodyPipeline returning scripted scansion per shatr text."""

    def __init__(self, script_map: dict[str, tuple[str, list[tuple[str, str]], str]]):
        self.script_map = script_map

    def _lookup(self, text: str):
        key = bahr_pipeline.strip_diacritics(text)
        if key in self.script_map:
            seq, wb, diac = self.script_map[key]
            return types.SimpleNamespace(
                text=text,
                diacritized=diac,
                arudi=diac,
                sequence=seq,
                problems=[],
                word_bits=wb,
            )
        # Fallback unknown pattern
        words = key.split() or [key]
        wb = [(w, "1010") for w in words]
        return types.SimpleNamespace(
            text=text,
            diacritized=text,
            arudi=text,
            sequence="".join(b for _, b in wb),
            problems=[],
            word_bits=wb,
        )

    def predict(self, text: str, **kwargs):
        return self._lookup(text)

    def predict_from_salah(self, salah_result: dict, **kwargs):
        return self._lookup("".join(salah_result["letters"]))


class TestBahrPipeline(unittest.TestCase):
    def setUp(self):
        bundle = _make_sample_bundle()
        self.roaa = bahr_pipeline.roaa_pipeline.LookupPipeline(bundle)

        self.taweel_seq = "11010110101011010110110"
        self.kamil_seq = "111011011101101110110"
        self.shared_3_5 = "101011010110"
        self.kamil_cross_broken = "11101101100110111010"  # foot 2 has 1 edit (from "فلكئنات")

        self.script = {
            # Unseen exact single meter (Kamel)
            "بيت غير موجود صحيح اول": (self.kamil_seq, [("بيت", "1110"), ("غير", "110"), ("موجود", "1110110"), ("صحيح", "1110110")], "بَيْتٌ غَيْرُ مَوْجُودٍ صَحِيحٌ أَوَّلُ"),
            "بيت غير موجود صحيح ثان": (self.kamil_seq, [("بيت", "1110110"), ("ثان", "11101101110110")], "بَيْتٌ غَيْرُ مَوْجُودٍ صَحِيحٌ ثَانِي"),
            # Ambiguous meter [3, 5] resolved by Kamel bayt
            "شطر مشترك اول": (self.shared_3_5, [("شطر", "101011"), ("مشترك", "010110")], "شَطْرٌ مُشْتَرَكٌ أَوَّلُ"),
            "شطر مشترك ثان": (self.shared_3_5, [("شطر", "101011"), ("ثان", "010110")], "شَطْرٌ مُشْتَرَكٌ ثَانِي"),
            # Cross-foot partial word near_miss
            "ولد الهدى فالكائنات ضياء": (
                self.kamil_cross_broken,
                [("ولد", "111"), ("الهدى", "0110"), ("فالكائنات", "11001101"), ("ضياء", "11010")],
                "وُلِدَ الْهُدَى فَالْكَائِنَاتُ ضِيَاءُ",
            ),
            "وفم الزمان تبسم وثناء": (
                "11101101110110111010",
                [("وفم", "111"), ("الزمان", "011011"), ("تبسم", "10110"), ("وثناء", "111010")],
                "وَفَمُ الزَّمَانِ تَبَسُّمٌ وَثَنَاءُ",
            ),
            # Verified replacement restoring foot 2 cleanly
            "ولد الهدى والمكرمات ضياء": (
                "11101101110110111010",
                [("ولد", "111"), ("الهدى", "0110"), ("والمكرمات", "11101101"), ("ضياء", "11010")],
                "وُلِدَ الْهُدَى وَالْمَكْرُمَاتُ ضِيَاءُ",
            ),
            # Multi-tafeelah broken shatr
            "شطر مكسور جدا اول": ("00001101010110101100001", [("شطر", "0000"), ("مكسور", "1101010110101100001")], "شطر مكسور جدا اول"),
        }
        self.layla = _FakeProsodyPipeline(self.script)
        self.engine = bahr_pipeline.BahrEngine(roaa_pipe=self.roaa, layla_pipe=self.layla)

    def test_case1_dataset_confirmation_yes_and_no_fallback(self):
        # Dataset row 1 in sample bundle: "أَفَاطِمَ مَهْلاً بَعْضَ هَذَا التَّدَلُّلِ"
        session = bahr_pipeline.BahrSession(engine=self.engine, use_llm=False)
        g = session.greet(generate_tts=False)
        self.assertEqual(g["case"], "greeting")
        self.assertIn("بُرَعِي", g["reply_ar"])

        t1 = session.start(
            "افاطم مهلا بعض هذا التدلل",
            "وان كنت قد ازمعت صرمي فاجملي",
            generate_tts=False,
        )
        self.assertEqual(t1["case"], "case_1_dataset_confirm")
        self.assertEqual(t1["state"], "awaiting_dataset_confirmation")
        self.assertIn("هو ده البيت", bahr_pipeline.strip_diacritics(t1["reply_ar"]))
        self.assertIn("bayt", t1["schema"])
        self.assertIsNotNone(t1["schema"]["tafeelah"])

        t2_yes = session.reply("آه هو ده", generate_tts=False)
        self.assertEqual(t2_yes["case"], "case_1_dataset_confirmed")
        self.assertEqual(t2_yes["state"], "resolved")
        plain_yes = bahr_pipeline.strip_diacritics(t2_yes["reply_ar"])
        self.assertIn("قاعدة البيانات", plain_yes)
        self.assertIn("امرؤ القيس", plain_yes)
        self.assertIn("الطويل", plain_yes)
        self.assertIn("عندك أبيات تاني", plain_yes)

        # Now test declining confirmation -> falls back to scansion directly
        self.script[normalize_for_lookup("افاطم مهلا بعض هذا التدلل")] = (
            self.kamil_seq, [("افاطم", "1110110"), ("مهلا", "11101101110110")], "أفاطم"
        )
        self.script[normalize_for_lookup("وان كنت قد ازمعت صرمي فاجملي")] = (
            self.kamil_seq, [("وان", "1110110"), ("فاجملي", "11101101110110")], "فاجملي"
        )
        session2 = bahr_pipeline.BahrSession(engine=self.engine, use_llm=False)
        session2.start("افاطم مهلا بعض هذا التدلل", "وان كنت قد ازمعت صرمي فاجملي", generate_tts=False)
        t2_no = session2.reply("لأ مش هو", generate_tts=False)
        self.assertEqual(t2_no["case"], "case_2_unseen_single_meter")
        self.assertEqual(t2_no["state"], "resolved")

    def test_case2_unseen_exact_single_meter(self):
        session = bahr_pipeline.BahrSession(engine=self.engine, use_llm=False)
        res = session.start("بيت غير موجود صحيح اول", "بيت غير موجود صحيح ثان", generate_tts=False)
        self.assertEqual(res["case"], "case_2_unseen_single_meter")
        self.assertEqual(res["state"], "resolved")
        plain = bahr_pipeline.strip_diacritics(res["reply_ar"])
        self.assertIn("الكامل", plain)
        self.assertIn("متفاعلن", plain)
        self.assertIn("عندك أبيات تاني", plain)
        self.assertEqual(res["schema"]["poem_meter"], 5)

    def test_case3_multi_meter_intersection(self):
        session = bahr_pipeline.BahrSession(engine=self.engine, use_llm=False)
        t1 = session.start("شطر مشترك اول", "شطر مشترك ثان", generate_tts=False)
        self.assertEqual(t1["case"], "case_3_multi_meter_ask_next")
        self.assertEqual(t1["state"], "awaiting_another_bayt")
        plain1 = bahr_pipeline.strip_diacritics(t1["reply_ar"])
        self.assertIn("البسيط", plain1)
        self.assertIn("الكامل", plain1)
        self.assertIn("بيت تاني", plain1)
        self.assertIn("تَقَاطُع", t1["reply_ar"])

        t2 = session.reply(("بيت غير موجود صحيح اول", "بيت غير موجود صحيح ثان"), generate_tts=False)
        self.assertEqual(t2["case"], "case_3_intersection_resolved")
        self.assertEqual(t2["state"], "resolved")
        plain2 = bahr_pipeline.strip_diacritics(t2["reply_ar"])
        self.assertIn("الكامل", plain2)
        self.assertIn("تَقَاطُع", t2["reply_ar"])
        self.assertIn("عندك أبيات تاني", plain2)
        self.assertEqual(t2["schema"]["poem_meter"], 5)

    def test_case4_near_miss_with_mocked_llm_and_verification(self):
        def fake_generate(**kwargs):
            return types.SimpleNamespace(
                text=json.dumps({
                    "broken_word": "فالكائنات",
                    "expected_tafeelah": "مُتَفَاعِلُنْ",
                    "suggested_words": ["والمكرماتُ", "والعالمونَ", "وَالْآيَاتُ"],
                    "repairs_by_meter": [
                        {
                            "meter_id": 5,
                            "meter_ar": "الكامل",
                            "broken_word": "فالكائنات",
                            "expected_tafeelah": "مُتَفَاعِلُنْ",
                            "suggested_words": ["والمكرماتُ", "والعالمونَ", "وَالْآيَاتُ"],
                        }
                    ],
                    "reply_ar": "اقتراح تصحيح",
                }, ensure_ascii=False)
            )

        self.engine.llm_client = types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=fake_generate)
        )
        session = bahr_pipeline.BahrSession(engine=self.engine, use_llm=True)
        res = session.start("ولد الهدى فالكائنات ضياء", "وفم الزمان تبسم وثناء", generate_tts=False)
        self.assertEqual(res["case"], "case_4_near_miss_1_meter")
        self.assertEqual(res["state"], "resolved")
        plain = bahr_pipeline.strip_diacritics(res["reply_ar"])
        self.assertIn("فالكائنات", plain)
        self.assertIn("والمكرمات", plain)
        self.assertIn("فالبيت اللي قلته كان", plain)
        self.assertIn("وبعد التعديل", plain)
        self.assertIn("عندك أبيات تاني", plain)
        self.assertEqual(
            res["llm_result"]["repairs_by_meter"][0]["prosody_verified_words"],
            ["والمكرماتُ"],
        )

    def test_case5_broken_multi_tafeelah_rejected(self):
        session = bahr_pipeline.BahrSession(engine=self.engine, use_llm=False)
        res = session.start("شطر مكسور جدا اول", "وفم الزمان تبسم وثناء", generate_tts=False)
        self.assertEqual(res["case"], "case_5_broken_multi_tafeelah")
        self.assertEqual(res["state"], "resolved")
        plain = bahr_pipeline.strip_diacritics(res["reply_ar"])
        self.assertIn("خلاص، مش هينفع، البيت ده مكسور", plain)
        self.assertIn("عندك أبيات تاني", plain)
        self.assertTrue(res["schema"]["is_broken"])
        self.assertIsNone(res["schema"]["poem_meter"])
        self.assertIsNone(res["schema"]["tafeelah"])


if __name__ == "__main__":
    unittest.main()
