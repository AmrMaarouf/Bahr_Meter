"""Unit tests for the Bahr_Meter Second_Phase Roaa lookup package."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import LookupDataBundle, load_all_tables  # noqa: E402
from lookup_index import LookupIndex, make_no_leak_index  # noqa: E402
from normalization import (  # noqa: E402
    as_list,
    check_normalization,
    guide_map,
    normalize_for_lookup,
    strip_diacritics,
    tam_label,
)
from pipeline import LookupPipeline, analyze_bayt, merge_results  # noqa: E402
from tafeelah_index import TafeelahIndex, classify_shatr  # noqa: E402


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
        self.assertEqual(res_bayt["match"]["meter_id"], 1)
        self.assertEqual(res_bayt["match"]["meter_ar"], "الطويل")

        res_shatr = self.pipe.analyze("شطر غير موجود", "وكما علمت شمائلي وتكرمي", use_fuzzy=False)
        self.assertEqual(res_shatr["status"], "found_in_dataset")
        self.assertEqual(res_shatr["match_type"], "exact_shatr")
        self.assertEqual(res_shatr["match"]["meter_id"], 5)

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

    def test_tafeelah_exact_and_near_miss_with_word_spans(self):
        self.assertEqual(self.pipe.tindex.n_inconsistent, 0)
        taweel_seq = "11010110101011010110110"
        exact = classify_shatr(taweel_seq, self.pipe.tindex)
        self.assertEqual(exact["status"], "exact")
        self.assertEqual(exact["meter_ids"], [1])

        # Flip one bit inside the 2nd foot (index 7: 0 -> 1)
        broken_seq = taweel_seq[:7] + "1" + taweel_seq[8:]
        word_bits = [
            ("أفاطم", "11010"),
            ("مهلا", "1101010"),
            ("بعض", "11010"),
            ("التدلل", "110110"),
        ]
        near = classify_shatr(broken_seq, self.pipe.tindex, word_bits=word_bits)
        self.assertEqual(near["status"], "near_miss")
        self.assertEqual(near["meter_ids"], [1])
        self.assertEqual(near["candidates"][0]["broken_foot_index"], 1)
        self.assertEqual(near["candidates"][0]["broken_words"], ["مهلا"])

    def test_merge_and_pipeline_fallback(self):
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

        disjoint = merge_results([
            {"status": "exact", "meter_ids": [1]},
            {"status": "exact", "meter_ids": [5]},
        ])
        self.assertEqual(disjoint["status"], "broken")
        self.assertEqual(disjoint["meter_ids"], [])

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
