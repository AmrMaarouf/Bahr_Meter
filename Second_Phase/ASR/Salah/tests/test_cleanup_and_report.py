import json
import os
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

import cleanup
import pipeline
import report_viewer
import rules
import stored_verse


class _DummyLookup:
    def __init__(self, hit=False):
        self._hit = hit

    def find_verse(self, text, max_rows=5):
        if self._hit:
            return {
                "found": True,
                "decision": "confident",
                "score": 96,
                "second_score": 61,
                "n_matches": 1,
                "meters": ["الرجز"],
                "meter_unique": True,
                "rows": [
                    {
                        "shatr_1": "أَنَا الَّذِي سَمَّتْنِي أُمِّي حَيْدَرَهْ",
                        "shatr_2": "ضِرْغَامُ آجَامٍ وَلَيْثُ قَسْوَرَهْ",
                        "poem_meter": "الرجز",
                        "poet_name": "علي بن أبي طالب",
                        "theme_id": 1,
                        "era_id": 2,
                    }
                ],
            }
        return {
            "found": False,
            "decision": "none",
            "score": 48,
            "second_score": 0,
            "n_matches": 0,
            "meters": [],
            "meter_unique": False,
            "rows": [],
        }


class TestCleanupAndReport(unittest.TestCase):
    def test_phonetic_fix_qaswara_accepted(self):
        shatrs = [
            "أنا الذي سمتني أمي حيدرة",
            "ضرغام أجام وليث كسورة",
        ]

        def fake_llm(system, user):
            self.assertIn("حيدرة", system)
            self.assertIn("قسورة", system)
            return json.dumps(
                {
                    "shatrs": [
                        "أنا الذي سمتني أمي حيدرة",
                        "ضرغام آجام وليث قسورة",
                    ]
                },
                ensure_ascii=False,
            )

        cleaned, info = cleanup.llm_cleanup(shatrs, call=fake_llm)
        self.assertEqual(cleaned, ["أنا الذي سمتني أمي حيدرة", "ضرغام آجام وليث قسورة"])
        self.assertTrue(info["used"])
        self.assertIsNone(info["error"])
        self.assertEqual(info["rejected"], [])
        self.assertEqual(info["deleted"], [])
        self.assertEqual(
            info["replaced"],
            [(1, [("أجام", "آجام"), ("كسورة", "قسورة")])],
        )

    def test_distant_fusha_replacement_rejected(self):
        shatrs = [
            "أنا الذي سمتني أمي حيدرة",
            "ضرغام أجام وليث قسورة",
        ]

        def fake_llm(system, user):
            return json.dumps(
                {
                    "shatrs": [
                        "أنا الذي سمتني أمي أسد",
                        "أسد غابات وليث قسورة",
                    ]
                },
                ensure_ascii=False,
            )

        cleaned, info = cleanup.llm_cleanup(shatrs, call=fake_llm)
        self.assertEqual(cleaned, shatrs)
        self.assertEqual(info["rejected"], [0, 1])
        self.assertFalse(info["used"])

    def test_stutter_deletion_and_phonetic_fix_together(self):
        shatrs = ["ضرغام آجام آجام وليث كسورة"]

        def fake_llm(system, user):
            return json.dumps(
                {"shatrs": ["ضرغام آجام وليث قسورة"]},
                ensure_ascii=False,
            )

        cleaned, info = cleanup.llm_cleanup(shatrs, call=fake_llm)
        self.assertEqual(cleaned, ["ضرغام آجام وليث قسورة"])
        self.assertEqual(info["rejected"], [])
        self.assertEqual(info["deleted"], [(0, ["آجام"])])
        self.assertEqual(info["replaced"], [(0, [("كسورة", "قسورة")])])

    def test_too_many_deletions_or_insertions_rejected(self):
        shatrs = ["كلمة أولى ثانية ثالثة رابعة"]

        def too_many_del(system, user):
            return json.dumps({"shatrs": ["كلمة رابعة"]}, ensure_ascii=False)

        cleaned, info = cleanup.llm_cleanup(shatrs, call=too_many_del)
        self.assertEqual(cleaned, shatrs)
        self.assertEqual(info["rejected"], [0])

        def hallucinated_insert(system, user):
            return json.dumps(
                {"shatrs": ["كلمة أولى ثانية ثالثة رابعة خامسة"]},
                ensure_ascii=False,
            )

        cleaned2, info2 = cleanup.llm_cleanup(shatrs, call=hallucinated_insert)
        self.assertEqual(cleaned2, shatrs)
        self.assertEqual(info2["rejected"], [0])

    def test_pipeline_miss_and_html_report_generation(self):
        lk_miss = _DummyLookup(hit=False)
        lk_hit = _DummyLookup(hit=True)

        def fake_llm(system, user):
            return json.dumps(
                {
                    "shatrs": [
                        "أنا الذي سمتني أمي حيدرة",
                        "ضرغام آجام وليث قسورة",
                    ]
                },
                ensure_ascii=False,
            )

        res_miss = pipeline.process_shatrs(
            ["أنا الذي سمتني أمي حيدرة", "ضرغام أجام وليث كسورة"],
            lk_miss,
            path="clip_miss.m4a",
            audio_seconds=6.2,
            asr_seconds=1.8,
            llm_call=fake_llm,
        )
        self.assertEqual(res_miss["source"], "Salah")
        self.assertEqual(res_miss["shatrs"][1], "ضرغام آجام وليث قسورة")
        self.assertIsNotNone(res_miss["rows"])
        self.assertEqual(len(res_miss["rows"]), 2)

        res_hit = pipeline.process_shatrs(
            ["انا الذي سمتني امي حيدره", "ضرغام اجام وليث قسوره"],
            lk_hit,
            path="clip_hit.m4a",
            audio_seconds=5.0,
            asr_seconds=1.4,
            llm_call=fake_llm,
        )
        self.assertEqual(res_hit["source"], "dataset")
        self.assertEqual(res_hit["meters"], ["الرجز"])
        self.assertEqual(res_hit["poet"], "علي بن أبي طالب")

        with tempfile.TemporaryDirectory() as tmp:
            html_path, json_path = report_viewer.save_report([res_miss, res_hit], out_dir=tmp)
            self.assertTrue(os.path.exists(html_path))
            self.assertTrue(os.path.exists(json_path))
            html_txt = Path(html_path).read_text(encoding="utf-8")
            self.assertIn("كسورة", html_txt)
            self.assertIn("قسورة", html_txt)
            self.assertIn("الرجز", html_txt)
            self.assertIn("علي بن أبي طالب", html_txt)

    def test_repo_parquet_path_resolved(self):
        self.assertTrue(os.path.exists(rules.LEARNED_PATH))
        self.assertTrue(pipeline.TEST_AUDIO_DIR.endswith("test_audio"))


if __name__ == "__main__":
    unittest.main()
