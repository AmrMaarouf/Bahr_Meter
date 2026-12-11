"""Unit tests for the Bahr_Meter Second_Phase Roaa lookup and LLM stage."""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import LookupDataBundle, load_all_tables  # noqa: E402
from llm_analyzer import analyze_with_llm, build_fallback_llm_result  # noqa: E402
from lookup_index import make_no_leak_index  # noqa: E402
from normalization import (  # noqa: E402
    as_list,
    check_normalization,
    guide_map,
    normalize_for_lookup,
    strip_diacritics,
    tam_label,
)
from pipeline import LookupPipeline, merge_results  # noqa: E402
from tafeelah_index import classify_shatr  # noqa: E402


def _make_sample_bundle() -> LookupDataBundle:
    meters_guide_df = pd.DataFrame([
        (1, "Taweel", "الطويل"),
        (3, "Baseet", "البسيط"),
        (5, "Kamel", "الكامل"),
    ], columns=["meter_id", "meter_en", "meter_ar"])

    era_guide_df = pd.DataFrame([
        (0, "غير معروف"),
        (5, "العصر الجاهلي"),
    ], columns=["era_id", "era_ar"])

    theme_guide_df = pd.DataFrame([
        (0, "غير معروف"),
        (3, "قصيدة المعلقات"),
    ], columns=["theme_id", "theme_ar"])

    foot_bits_df = pd.DataFrame([
        ("فَعُولُنْ", "11010"),
        ("مَفَاعِيلُنْ", "1101010"),
        ("فَعُولُ", "1101"),
        ("مَفَاعِلُنْ", "110110"),
        ("مُتَفَاعِلُنْ", "1110110"),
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
            # Shared prosodic sequence between two meters to test intersection / ambiguity
            "sequence": "101011010110",
            "meter_id": [3, 5],
            "feet": [["مُسْتَفْعِلُنْ", "فَاعِلُنْ"], ["مُسْتَفْعِلُنْ", "فَاعِلُنْ"]],
            "n_feet": [2, 2],
            "is_tam": [0, 0],
        },
    ])

    ardui_df = pd.DataFrame([
        {"pattern": "11010110101011010110110"},
    ])

    s1 = "أَفَاطِمَ مَهْلاً بَعْضَ هَذَا التَّدَلُّلِ"
    s2 = "وَإِنْ كُنْتِ قَدْ أَزْمَعْتِ صَرْمِي فَأَجْمِلِي"
    s3 = "وَإِذَا صَحَوْتُ فَمَا أُقَصِّرُ عَنْ نَدًى"
    s4 = "وَكَمَا عَلِمْتِ شَمَائِلِي وَتَكَرُّمِي"

    lookup_df = pd.DataFrame([
        {
            "poem_meter": 1,
            "shatr_1": s1,
            "shatr_2": s2,
            "shatr_1_clean": normalize_for_lookup(s1),
            "shatr_2_clean": normalize_for_lookup(s2),
            "poet_name": "امرؤ القيس",
            "theme_id": 3,
            "era_id": 5,
        },
        {
            "poem_meter": 5,
            "shatr_1": s3,
            "shatr_2": s4,
            "shatr_1_clean": normalize_for_lookup(s3),
            "shatr_2_clean": normalize_for_lookup(s4),
            "poet_name": "عنترة بن شداد",
            "theme_id": 0,
            "era_id": 5,
        },
    ])

    return LookupDataBundle(
        lookup_df=lookup_df,
        tafeelah_df=tafeelah_df,
        ardui_df=ardui_df,
        foot_bits_df=foot_bits_df,
        meters_guide_df=meters_guide_df,
        era_guide_df=era_guide_df,
        theme_guide_df=theme_guide_df,
    )


class LookupTests(unittest.TestCase):
    def setUp(self):
        self.bundle = _make_sample_bundle()
        self.pipe = LookupPipeline(self.bundle)

    def test_normalization_and_helpers(self):
        self.assertEqual(normalize_for_lookup("أَفَاطِمَ ـ مَهْلاً"), "افاطم مهلا")
        self.assertEqual(strip_diacritics("أَفَاطِمَةُ"), "أفاطمة")
        self.assertEqual(check_normalization(self.bundle.lookup_df), 1.0)
        self.assertEqual(as_list("[1, 3]"), [1, 3])
        self.assertEqual(tam_label(1), "تام")
        self.assertEqual(guide_map(self.bundle.meters_guide_df)[1], "الطويل")

    def test_exact_bayt_and_shatr_lookup(self):
        res_bayt = self.pipe.analyze(
            "افاطم مهلا بعض هذا التدلل",
            "وان كنت قد ازمعت صرمي فاجملي",
            use_fuzzy=False,
        )
        self.assertEqual(res_bayt["status"], "found_in_dataset")
        self.assertEqual(res_bayt["match_type"], "exact_bayt")
        self.assertFalse(res_bayt["is_broken"])
        self.assertTrue(res_bayt["belongs_to_meter"])
        self.assertEqual(res_bayt["meter_ids"], [1])

        res_shatr = self.pipe.analyze("شطر غير موجود", "وكما علمت شمائلي وتكرمي", use_fuzzy=False)
        self.assertEqual(res_shatr["status"], "found_in_dataset")
        self.assertEqual(res_shatr["match_type"], "exact_shatr")
        self.assertEqual(res_shatr["meter_ids"], [5])

    def test_single_shatr_match_does_not_mask_broken_other_shatr_when_sequences_given(self):
        # First shatr exists in lookup, second shatr is altered and broken in 2 feet
        res = self.pipe.analyze(
            "أفاطم مهلا بعض هذا التدلل",
            "شطر مختلف تماما ومكسور الوزن",
            seq1="11010110101011010110110",
            seq2="00010110101011010110000",
            use_fuzzy=False,
        )
        self.assertEqual(res["status"], "broken")
        self.assertTrue(res["is_broken"])
        self.assertFalse(res["belongs_to_meter"])

    def test_fuzzy_lookup_tolerates_asr_typo(self):
        res = self.pipe.analyze("افاطم مهلا بعض هدا التدلل", "شطر اخر")
        self.assertEqual(res["status"], "found_in_dataset")
        self.assertEqual(res["match_type"], "fuzzy_shatr")
        self.assertGreaterEqual(res["score"], 88.0)

    def test_no_leak_excludes_test_bayts(self):
        test_df = self.bundle.lookup_df.iloc[:1]
        clean_idx = make_no_leak_index(
            self.bundle.lookup_df,
            self.pipe.meter_map,
            self.pipe.era_map,
            self.pipe.theme_map,
            test_df,
        )
        self.assertEqual(len(clean_idx.df), 1)
        self.assertEqual(clean_idx.lookup_bayt(test_df.iloc[0]["shatr_1"], test_df.iloc[0]["shatr_2"]), [])

    def test_tafeelah_exact_near_miss_and_multi_tafeelah_broken(self):
        self.assertEqual(self.pipe.tindex.n_inconsistent, 0)
        taweel_seq = "11010110101011010110110"
        exact = classify_shatr(taweel_seq, self.pipe.tindex)
        self.assertEqual(exact["status"], "exact")
        self.assertEqual(exact["meter_ids"], [1])

        # Flip one bit inside the 2nd foot (index 7: 0 -> 1)
        broken_one = taweel_seq[:7] + "1" + taweel_seq[8:]
        word_bits = [
            ("أفاطم", "11010"),
            ("مهلا", "1101010"),
            ("بعض", "11010"),
            ("التدلل", "110110"),
        ]
        near = classify_shatr(broken_one, self.pipe.tindex, word_bits=word_bits)
        self.assertEqual(near["status"], "near_miss")
        self.assertTrue(near["belongs_to_meter"])
        self.assertEqual(near["meter_ids"], [1])
        self.assertEqual(near["candidates"][0]["broken_foot_index"], 1)
        self.assertEqual(near["candidates"][0]["expected_foot_bits"], "1101010")
        self.assertEqual(near["candidates"][0]["broken_words"], ["مهلا"])

        # Flip bits in two different feet (foot 0 at idx 0 and foot 3 at idx 22) -> multi_tafeelah broken
        broken_two = "0" + taweel_seq[1:22] + "1"
        multi = classify_shatr(broken_two, self.pipe.tindex)
        self.assertEqual(multi["status"], "broken")
        self.assertFalse(multi["belongs_to_meter"])
        self.assertEqual(multi["break_reason"], "multi_tafeelah")
        self.assertEqual(multi["meter_ids"], [])

    def test_bayt_broken_across_both_shatrs_rejected(self):
        taweel_seq = "11010110101011010110110"
        broken_one = taweel_seq[:7] + "1" + taweel_seq[8:]
        # Both shatr 1 and shatr 2 are near_miss -> 2 broken tafeelahs in the bayt -> broken / not in meter
        res = self.pipe.analyze(
            "شطر اول مكسور",
            "شطر ثاني مكسور",
            seq1=broken_one,
            seq2=broken_one,
            use_fuzzy=False,
            use_lookup=False,
        )
        self.assertEqual(res["status"], "broken")
        self.assertTrue(res["is_broken"])
        self.assertFalse(res["belongs_to_meter"])
        self.assertEqual(res["break_scope"], "multi_tafeelah")

    def test_merge_and_multi_bayt_analysis(self):
        needs_seq = self.pipe.analyze("شطر مجهول اول", "شطر مجهول ثاني", use_fuzzy=False)
        self.assertEqual(needs_seq["status"], "not_in_dataset_needs_sequences")

        ambiguous = self.pipe.analyze(
            "شطر مجهول اول",
            "شطر مجهول ثاني",
            seq1="101011010110",
            seq2="101011010110",
            use_fuzzy=False,
        )
        self.assertEqual(ambiguous["status"], "exact")
        self.assertTrue(ambiguous["need_another_bayt"])
        self.assertEqual([m["meter_id"] for m in ambiguous["meters"]], [3, 5])

        # Second bayt resolves the ambiguity to Kamel (5)
        resolved = self.pipe.analyze_poem([
            {"shatr_1": "أ", "shatr_2": "ب", "seq_1": "101011010110", "seq_2": "101011010110"},
            {"shatr_1": "ج", "shatr_2": "د", "seq_1": "111011011101101110110", "seq_2": "111011011101101110110"},
        ], use_fuzzy=False, use_lookup=False)
        self.assertEqual(resolved["status"], "exact")
        self.assertEqual(resolved["meter_ids"], [5])
        self.assertFalse(resolved["need_another_bayt"])

        # Multiple broken bayts -> broken / not belonging to any meter
        taweel_seq = "11010110101011010110110"
        broken_one = taweel_seq[:7] + "1" + taweel_seq[8:]
        multi_broken_poem = self.pipe.analyze_poem([
            {"shatr_1": "أ", "shatr_2": "ب", "seq_1": taweel_seq, "seq_2": broken_one},
            {"shatr_1": "ج", "shatr_2": "د", "seq_1": taweel_seq, "seq_2": broken_one},
        ], use_fuzzy=False, use_lookup=False)
        self.assertEqual(multi_broken_poem["status"], "broken")
        self.assertFalse(multi_broken_poem["belongs_to_meter"])
        self.assertEqual(multi_broken_poem["break_scope"], "multi_bayt")

        disjoint = merge_results([
            {"status": "exact", "meter_ids": [1]},
            {"status": "exact", "meter_ids": [5]},
        ])
        self.assertEqual(disjoint["status"], "broken")
        self.assertEqual(disjoint["break_scope"], "meter_mismatch")

    def test_llm_fallback_and_mocked_gemini(self):
        # 1) Found in dataset -> fallback & tts_schema (with verse + tafeelah, NO LLM call)
        called_unexpected = []
        spy_client = types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=lambda **kw: called_unexpected.append(kw))
        )
        found = self.pipe.analyze_with_llm(
            "افاطم مهلا بعض هذا التدلل",
            "وان كنت قد ازمعت صرمي فاجملي",
            use_fuzzy=False,
            use_llm=True,
            llm_client=spy_client,
        )
        self.assertEqual(called_unexpected, [])
        self.assertEqual(found["llm"]["case"], "valid_in_dataset")
        self.assertEqual(found["llm"]["poet_name"], "امرؤ القيس")
        self.assertEqual(found["llm"]["tts_schema"]["poem_meter"], 1)
        self.assertIn("أَفَاطِمَ", found["llm"]["tts_schema"]["bayt"])
        self.assertIsNotNone(found["llm"]["tts_schema"]["tafeelah"])
        self.assertEqual(found["llm"]["tts_schema"]["tafeelah"]["meter_id"], 1)
        self.assertFalse(found["llm"]["tts_schema"]["is_broken"])

        # 2) Single-tafeelah break -> mocked Gemini with 429 fallback
        taweel_seq = "11010110101011010110110"
        broken_one = taweel_seq[:7] + "1" + taweel_seq[8:]
        single_break = self.pipe.analyze(
            "أفاطم مهلا بعض هذا التدلل",
            "وإن كنت قد أزمعت صرمي فأجملي",
            seq1=broken_one,
            seq2=taweel_seq,
            word_bits1=[("أفاطم", "11010"), ("مهلا", "1101010"), ("بعض", "11010"), ("التدلل", "110110")],
            use_fuzzy=False,
            use_lookup=False,
        )

        calls = []

        class _RateLimitErr(Exception):
            status_code = 429

        def fake_generate_content(**kwargs):
            calls.append(kwargs["model"])
            if len(calls) == 1:
                raise _RateLimitErr("429")
            payload = {
                "case": "broken_single_tafeelah",
                "is_broken": True,
                "belongs_to_meter": True,
                "meter_ar": "الطويل",
                "broken_word": "مهلا",
                "expected_tafeelah": "مَفَاعِيلُنْ",
                "suggested_words": ["رويداً", "تمهّلْ", "قليلاً"],
                "reply_ar": "البيت مكسور في تفعيلة واحدة على بحر الطويل، الكلمة المكسورة هي مهلا.",
            }
            return types.SimpleNamespace(text=json.dumps(payload, ensure_ascii=False))

        fake_client = types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=fake_generate_content)
        )
        llm_out = analyze_with_llm(single_break, client=fake_client, use_llm=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(llm_out["case"], "broken_single_tafeelah")
        self.assertEqual(llm_out["broken_word"], "مهلا")
        self.assertEqual(llm_out["suggested_words"], ["رويداً", "تمهّلْ", "قليلاً"])
        self.assertTrue(llm_out["tts_schema"]["is_broken"])
        self.assertEqual(llm_out["tts_schema"]["poem_meter"], 1)

        # 3) Multi-tafeelah broken -> grounded invariant enforces broken_not_in_any_meter
        broken_two = "0" + taweel_seq[1:22] + "1"
        multi_break = self.pipe.analyze("شطر 1", "شطر 2", seq1=broken_two, seq2=taweel_seq, use_lookup=False)
        fallback_multi = analyze_with_llm(multi_break, use_llm=False)
        self.assertEqual(fallback_multi["case"], "broken_not_in_any_meter")
        self.assertFalse(fallback_multi["belongs_to_meter"])
        self.assertIsNone(fallback_multi["tts_schema"]["poem_meter"])
        self.assertIsNone(fallback_multi["tts_schema"]["tafeelah"])

        # 4) Cross-foot partial word ("فالكائنات" spilling from foot 2 into foot 3)
        kamil_bundle = _make_sample_bundle()
        kamil_bundle.foot_bits_df = pd.concat([
            kamil_bundle.foot_bits_df,
            pd.DataFrame([("مُتَفَاعِلْ", "111010")], columns=["foot", "bits"]),
        ], ignore_index=True)
        kamil_bundle.tafeelah_df = pd.concat([
            kamil_bundle.tafeelah_df,
            pd.DataFrame([{
                "sequence": "11101101110110111010",
                "meter_id": [5],
                "feet": [["مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ", "مُتَفَاعِلْ"]],
                "n_feet": [3],
                "is_tam": [1],
            }]),
        ], ignore_index=True)
        kamil_pipe = LookupPipeline(kamil_bundle)
        # Word 2 "فالكائنات" covers foot 2 bits + 1st bit of foot 3; break inside foot 2 ("10001101" -> "فلكئنات")
        wb_broken = [
            ("ولد", "111"),
            ("الهدى", "0110"),
            ("فالكائنات", "11001101"),
            ("ضياء", "11010"),
        ]
        broken_seq = "".join(b for _, b in wb_broken)
        nm_cross = kamil_pipe.analyze(
            "ولد الهدى فالكائنات ضياء",
            "وفم الزمان تبسم وثناء",
            seq1=broken_seq,
            seq2="11101101110110111010",
            word_bits1=wb_broken,
            use_fuzzy=False,
            use_lookup=False,
        )
        self.assertEqual(nm_cross["status"], "near_miss")
        det = nm_cross["broken_details"][0]
        self.assertEqual(det["broken_words"], ["فالكائنات"])
        self.assertTrue(det["spills_across_feet"])
        self.assertEqual(det["broken_word_details"][0]["word"], "فالكائنات")
        self.assertTrue(det["broken_word_details"][0]["spans_next_foot"])

        # 5) Two-meter near_miss repairs_by_meter check
        two_meter_analysis = {
            "status": "near_miss",
            "asr_shatr_1": "يا ليل الصب متى غده",
            "asr_shatr_2": "أقيام الساعة موعده",
            "meters": [{"meter_id": 1, "meter_ar": "الطويل"}, {"meter_id": 5, "meter_ar": "الكامل"}],
            "broken_details": [
                {
                    "meter_id": 1,
                    "meter_ar": "الطويل",
                    "shatr_index": 1,
                    "shatr_text": "يا ليل الصب متى غده",
                    "expected_feet": ["فَعُولُنْ", "مَفَاعِيلُنْ"],
                    "broken_foot_index_1based": 2,
                    "expected_foot": "مَفَاعِيلُنْ",
                    "expected_foot_bits": "1101010",
                    "broken_words": ["متى"],
                    "spills_across_feet": False,
                },
                {
                    "meter_id": 5,
                    "meter_ar": "الكامل",
                    "shatr_index": 1,
                    "shatr_text": "يا ليل الصب متى غده",
                    "expected_feet": ["مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ"],
                    "broken_foot_index_1based": 2,
                    "expected_foot": "مُتَفَاعِلُنْ",
                    "expected_foot_bits": "1110110",
                    "broken_words": ["متى"],
                    "spills_across_feet": False,
                },
            ],
        }

        def fake_two_meter(**kwargs):
            return types.SimpleNamespace(
                text=json.dumps({
                    "broken_word": "متى",
                    "expected_tafeelah": "مَفَاعِيلُنْ",
                    "suggested_words": ["أينَ", "هَلَّا", "لَعَلَّ"],
                    "repairs_by_meter": [
                        {
                            "meter_id": 1,
                            "meter_ar": "الطويل",
                            "broken_word": "متى",
                            "expected_tafeelah": "مَفَاعِيلُنْ",
                            "suggested_words": ["أينَ", "هَلَّا", "لَعَلَّ"],
                        },
                        {
                            "meter_id": 5,
                            "meter_ar": "الكامل",
                            "broken_word": "متى",
                            "expected_tafeelah": "مُتَفَاعِلُنْ",
                            "suggested_words": ["وَمَتَى", "أَوَلَمْ", "وَهَلْ"],
                        },
                    ],
                    "reply_ar": "خياران للإصلاح.",
                }, ensure_ascii=False)
            )

        fake_two_client = types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=fake_two_meter)
        )
        two_out = analyze_with_llm(two_meter_analysis, client=fake_two_client, use_llm=True)
        self.assertEqual(len(two_out["repairs_by_meter"]), 2)
        self.assertEqual(two_out["repairs_by_meter"][0]["suggested_words"], ["أينَ", "هَلَّا", "لَعَلَّ"])
        self.assertIn("أينَ", two_out["repairs_by_meter"][0]["repaired_shatrs"][0])
        self.assertEqual(two_out["repairs_by_meter"][1]["meter_ar"], "الكامل")
        self.assertIn("وَمَتَى", two_out["repairs_by_meter"][1]["repaired_shatrs"][0])

    def test_local_parquet_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Final_Data" / "Guides").mkdir(parents=True)
            self.bundle.lookup_df.to_parquet(root / "Final_Data" / "Ashaar_lookup.parquet", index=False)
            self.bundle.tafeelah_df.to_parquet(root / "Final_Data" / "Ashaar_tafeelah_clean.parquet", index=False)
            self.bundle.ardui_df.to_parquet(root / "Final_Data" / "Ashaar_ardui.parquet", index=False)
            self.bundle.foot_bits_df.to_parquet(root / "Final_Data" / "Guides" / "foot_to_bits.parquet", index=False)
            self.bundle.meters_guide_df.to_parquet(root / "Final_Data" / "Guides" / "meters_guide.parquet", index=False)
            self.bundle.era_guide_df.to_parquet(root / "Final_Data" / "Guides" / "era_guide.parquet", index=False)
            self.bundle.theme_guide_df.to_parquet(root / "Final_Data" / "Guides" / "theme_guide.parquet", index=False)

            loaded = load_all_tables(local_dir=root)
            self.assertEqual(len(loaded.lookup_df), 2)
            self.assertEqual(len(loaded.tafeelah_df), 3)

    @unittest.skipUnless(os.environ.get("LIVE_HF_TEST") == "1", "Set LIVE_HF_TEST=1 to run live HuggingFace test")
    def test_live_huggingface_smoke(self):
        pipe = LookupPipeline.from_sources(max_rows=500)
        self.assertGreater(len(pipe.bundle.lookup_df), 0)
        self.assertEqual(pipe.tindex.n_inconsistent, 0)


if __name__ == "__main__":
    unittest.main()
