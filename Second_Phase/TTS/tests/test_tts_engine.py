import asyncio
import base64
import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _make_wav_bytes(duration_ms: int = 100, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(rate * duration_ms / 1000)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _import_tts_engine():
    """Import tts_engine cleanly, mocking google.genai/pydub only if absent locally."""
    has_genai = importlib.util.find_spec("google.genai") is not None
    has_pydub = importlib.util.find_spec("pydub") is not None
    if has_genai and has_pydub:
        import tts_engine
        return tts_engine, False

    if not has_genai:
        g_mod = types.ModuleType("google")
        ga_mod = types.ModuleType("google.genai")
        err_mod = types.ModuleType("google.genai.errors")

        class _MockAPIError(Exception):
            def __init__(self, code: int = 500, response_json=None, response=None):
                super().__init__(str(response_json or code))
                self.code = code
                self.response_json = response_json or {}

        class _MockClient:
            def __init__(self, **kw):
                for k, v in kw.items():
                    setattr(self, k, v)

        err_mod.APIError = _MockAPIError
        ga_mod.errors = err_mod
        ga_mod.Client = _MockClient
        g_mod.genai = ga_mod
        sys.modules.setdefault("google", g_mod)
        sys.modules.setdefault("google.genai", ga_mod)
        sys.modules.setdefault("google.genai.errors", err_mod)

    if not has_pydub:
        pd_mod = types.ModuleType("pydub")

        class _FakeSeg:
            def __init__(self, raw: bytes):
                self.raw = raw

            @classmethod
            def from_file(cls, fp, format="wav"):
                return cls(fp.read())

            @classmethod
            def from_raw(cls, fp, **kwargs):
                return cls(fp.read())

            @classmethod
            def silent(cls, duration_ms: int):
                return cls(b"\x00" * max(1, duration_ms))

            def __add__(self, other):
                return _FakeSeg(self.raw + other.raw)

            def export(self, out_file, **kwargs):
                if hasattr(out_file, "write"):
                    out_file.write(self.raw)
                else:
                    Path(out_file).write_bytes(self.raw)

        pd_mod.AudioSegment = _FakeSeg
        sys.modules.setdefault("pydub", pd_mod)

    import tts_engine
    return tts_engine, True


tts_engine, USING_MOCK_DEPS = _import_tts_engine()


class TestTTSEngine(unittest.TestCase):
    def test_full_lookup_reply_with_ids(self):
        schema = {
            "is_broken": False,
            "poet_name": "امرؤ القيس",
            "poem_meter": 1,
            "era_id": 5,
            "theme_id": 3,
            "shatr_1": "أَفَاطِمَ مَهْلاً بَعْضَ هَذَا التَّدَلُّلِ",
            "shatr_2": "وَإِنْ كُنْتِ قَدْ أَزْمَعْتِ صَرْمِي فَأَجْمِلِي",
        }
        reply = tts_engine.build_friendly_reply(schema)
        self.assertIn("بحر الطويل", reply)
        self.assertIn("امرؤ القيس", reply)
        self.assertIn("العصر الجاهلي", reply)
        self.assertIn("قصيدة المعلقات", reply)
        self.assertIn("اسمعه معايا كده", reply)

    def test_meter_only_reply_uses_long_egyptian_phrase(self):
        schema = {
            "is_broken": False,
            "poet_name": "غير معروف",
            "poem_meter": "الكامل",
            "era_id": 0,
            "theme_id": 0,
            "shatr_1": "وَإِذَا صَحَوْتُ",
            "shatr_2": "وَكَمَا عَلِمْتِ",
        }
        reply = tts_engine.build_friendly_reply(schema)
        self.assertIn("بص يا سيدي", reply)
        self.assertIn("الكامل", reply)
        self.assertNotIn("غير معروف", reply)

    def test_broken_verse_reply(self):
        schema = {
            "is_broken": True,
            "poem_meter": 3,
            "broken_reason": "الشطر التاني مكسور",
            "shatr_1": "إِنَّ الثَّمَانِينَ",
            "shatr_2": "قَدْ أَحْوَجَتْ سَمْعِي",
        }
        reply = tts_engine.build_friendly_reply(schema)
        self.assertIn("كسر في الوزن", reply)
        self.assertIn("البسيط", reply)
        self.assertIn("الشطر التاني مكسور", reply)
        self.assertNotIn("اسمعه معايا كده", reply)

    def test_verses_list_extraction(self):
        schema = {
            "verses": [
                {"shatr_1": "شطر ١", "shatr_2": "شطر ٢"},
                {"shatr_1": "شطر ٣", "shatr_2": "شطر ٤"},
            ]
        }
        txt = tts_engine._extract_verse_text(schema)
        self.assertEqual(txt, "شطر ١\nشطر ٢\n\nشطر ٣\nشطر ٤")

    def test_respond_with_tts_429_fallback_and_cache(self):
        wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
        calls = []

        class _RateLimitErr(Exception):
            status_code = 429

        async def fake_create(**kwargs):
            model = kwargs["model"]
            calls.append(model)
            if model == tts_engine.MODELS[0]:
                raise _RateLimitErr("rate limit")
            return types.SimpleNamespace(output_audio=types.SimpleNamespace(data=wav_b64))

        fake_client = types.SimpleNamespace(
            aio=types.SimpleNamespace(
                interactions=types.SimpleNamespace(create=fake_create)
            )
        )
        schema = {
            "is_broken": False,
            "poet_name": "غير معروف",
            "poem_meter": 5,
            "shatr_1": "وَإِذَا صَحَوْتُ فَمَا أُقَصِّرُ عَنْ نَدًى",
            "shatr_2": "وَكَمَا عَلِمْتِ شَمَائِلِي وَتَكَرُّمِي",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out1 = asyncio.run(
                tts_engine.respond_with_tts(schema, out_dir=tmp, client=fake_client, output_format="wav")
            )
            self.assertTrue(out1.exists())
            self.assertGreater(out1.stat().st_size, 0)
            self.assertEqual(len(calls), 4)

            out2 = asyncio.run(
                tts_engine.respond_with_tts(schema, out_dir=tmp, client=fake_client, output_format="wav")
            )
            self.assertEqual(out1, out2)
            self.assertEqual(len(calls), 4)

    def test_broken_verse_skips_recitation_by_default(self):
        wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
        calls = []

        async def fake_create(**kwargs):
            calls.append(kwargs["input"][0]["content"][0]["text"])
            return types.SimpleNamespace(output_audio=types.SimpleNamespace(data=wav_b64))

        fake_client = types.SimpleNamespace(
            aio=types.SimpleNamespace(
                interactions=types.SimpleNamespace(create=fake_create)
            )
        )
        schema = {
            "is_broken": True,
            "poem_meter": 3,
            "shatr_1": "شطر ١",
            "shatr_2": "شطر ٢",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = asyncio.run(
                tts_engine.respond_with_tts(schema, out_dir=tmp, client=fake_client, output_format="wav")
            )
            self.assertTrue(out.exists())
            self.assertEqual(len(calls), 1)
            self.assertIn("كسر في الوزن", calls[0])

    def test_burai_greeting_diacritization_and_episode_outro(self):
        greeting = tts_engine.build_greeting_schema()
        g_reply = tts_engine.build_friendly_reply(greeting)
        self.assertIn("بُرَعِي", g_reply)
        self.assertIn("أَرْوَاحِ الْمَعَانِي", g_reply)
        self.assertIn("الدَّاتَا سِتْ", g_reply)

        self.assertEqual(tts_engine.diacritize_meter(1), "الطَّوِيل")
        self.assertEqual(tts_engine.diacritize_tafeelah("مسْتفْع لنْ"), "مُسْتَفْعِلُنْ")
        self.assertEqual(tts_engine.diacritize_poet("امرؤ القيس"), "امْرُؤُ الْقَيْسِ")

        c3_ask = tts_engine.build_friendly_reply({
            "case": "case_3_multi_meter_ask_next",
            "candidate_meters": [11, 16],
            "tafeelah": {"shatr_1_feet": ["فاعلاتنْ", "مسْتفْع لنْ", "فاعلا"], "shatr_2_feet": ["فاعلاتنْ", "مسْتفْع لنْ", "فاعلا"]},
        })
        self.assertIn("تَقَاطُع", c3_ask)
        self.assertIn("الْخَفِيف", c3_ask)
        self.assertIn("الْمُتَدَارَك", c3_ask)
        self.assertIn("مُسْتَفْعِلُنْ", c3_ask)

        wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
        calls = []

        async def fake_create(**kwargs):
            calls.append(kwargs["input"][0]["content"][0]["text"])
            return types.SimpleNamespace(output_audio=types.SimpleNamespace(data=wav_b64))

        fake_client = types.SimpleNamespace(
            aio=types.SimpleNamespace(interactions=types.SimpleNamespace(create=fake_create))
        )
        schema_recite = {
            "case": "case_2_unseen_single_meter",
            "end_episode": True,
            "is_broken": False,
            "poem_meter": 1,
            "shatr_1": "سَمَا فِي سَمَاءِ الْعِلْمِ",
            "shatr_2": "فَأَشْرَقَ نُورُ الْحَقِّ",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = asyncio.run(tts_engine.respond_with_tts(schema_recite, out_dir=tmp, client=fake_client, output_format="wav"))
            self.assertTrue(out.exists())
        # reply + recitation + outro = 3 TTS calls
        self.assertEqual(len(calls), 3)
        self.assertIn("بَحْرِ الطَّوِيل", calls[0])
        self.assertEqual(calls[2], tts_engine.EPISODE_OUTRO_TTS)

    @unittest.skipUnless(os.environ.get("LIVE_TTS_TEST") == "1", "Set LIVE_TTS_TEST=1 to run live Gemini TTS test")
    def test_live_gemini_tts_smoke(self):
        schema = {
            "is_broken": False,
            "poet_name": "امرؤ القيس",
            "poem_meter": 1,
            "era_id": 5,
            "theme_id": 3,
            "shatr_1": "أَفَاطِمَ مَهْلاً بَعْضَ هَذَا التَّدَلُّلِ",
            "shatr_2": "وَإِنْ كُنْتِ قَدْ أَزْمَعْتِ صَرْمِي فَأَجْمِلِي",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = tts_engine.respond_with_tts_sync(schema, out_dir=tmp, output_format="mp3")
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
