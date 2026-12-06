"""
Docker-ready Arabic Poetry TTS engine for Bahr_Meter.

Generates an Egyptian Arabic friendly analysis reply followed by calm,
natural Classical Arabic recitation of the verse using Gemini TTS.
"""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

from google import genai
from pydub import AudioSegment

# Canonical 16 classical meters (matching Final_Data/Guides/meters_guide.parquet)
METER_EGY: dict[int, str] = {
    1: "الطويل",
    2: "المديد",
    3: "البسيط",
    4: "الوافر",
    5: "الكامل",
    6: "الهزج",
    7: "الرجز",
    8: "الرمل",
    9: "السريع",
    10: "المنسرح",
    11: "الخفيف",
    12: "المضارع",
    13: "المقتضب",
    14: "المجتث",
    15: "المتقارب",
    16: "المتدارك",
}

# Canonical eras (matching Final_Data/Guides/era_guide.parquet)
ERA_MAP: dict[int, str] = {
    0: "غير معروف",
    1: "العصر الأموي",
    2: "العصر الأندلسي",
    3: "العصر الأيوبي",
    4: "العصر الإسلامي",
    5: "العصر الجاهلي",
    6: "العصر الحديث",
    7: "العصر العباسي",
    8: "العصر العثماني",
    9: "العصر الفاطمي",
    10: "العصر المملوكي",
    11: "المخضرمين",
    12: "المغرب والأندلس",
    13: "عصر بين الدولتين",
    14: "قبل الإسلام",
}

# Canonical themes (matching Final_Data/Guides/theme_guide.parquet)
THEME_MAP: dict[int, str] = {
    0: "غير معروف",
    1: "قصيدة اعتذار",
    2: "قصيدة الاناشيد",
    3: "قصيدة المعلقات",
    4: "قصيدة حزينه",
    5: "قصيدة دينية",
    6: "قصيدة ذم",
    7: "قصيدة رثاء",
    8: "قصيدة رومنسيه",
    9: "قصيدة سياسية",
    10: "قصيدة شوق",
    11: "قصيدة عامه",
    12: "قصيدة عتاب",
    13: "قصيدة غزل",
    14: "قصيدة فراق",
    15: "قصيدة قصيره",
    16: "قصيدة مدح",
    17: "قصيدة هجاء",
    18: "قصيدة وطنيه",
}

REPLY_STYLE = (
    "شاب مصري من القاهرة بيتكلم باللهجة المصرية القاهرية الطبيعية، "
    "بنبرة ثابتة وهادئة وودودة وإيقاع متزن، كأنه بيكلم صاحبه في قعدة عادية بدون أي فصحى"
)
POEM_STYLE = (
    "ألقِ هذا البيت من الشعر العربي الفصيح بصوت رجولي دافئ وحنون، "
    "بطبقة صوت متوسطة تميل للعمق من غير خشونة ولا همس، "
    "ونبرة صافية ونقية ومخارج حروف واضحة. "
    "إيقاع هادئ بين البطيء والمتوسط بشرط أن يقال الشطر بدون تقطيع في النصف، بشاعرية رقيقة وحنين خفيف "
    "وكأن في الصوت ابتسامة صغيرة مطمئنة، من غير مبالغة أو تمثيل. "
    "حافظ على نفس النبرة والسرعة من أول كلمة لآخر كلمة، "
    "والتزم بنطق كل كلمة بحروفها وتشكيلها المكتوب تماماً دون إضافة أي حرف أو تاء غير مكتوبة"
)
MODELS = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]


def _load_api_key() -> str:
    """Resolve GEMINI_API_KEY (or GOOGLE_API_KEY) from environment or .env without logging it."""
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        key = os.environ.get(var_name, "").strip()
        if key:
            return key

    for base in (Path.cwd(), Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[3]):
        env_path = base / ".env"
        if env_path.exists():
            env_map = {}
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                val = v.strip().strip('"').strip("'")
                if val:
                    env_map[k.strip()] = val
            for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                if var_name in env_map:
                    return env_map[var_name]
    raise EnvironmentError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment or .env")


def _resolve_mapped(value: Any, lookup: dict[int, str]) -> str:
    if value is None:
        return ""
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        s = lookup.get(int(str(value).strip()), "")
    else:
        s = str(value).strip()
    return "" if s in ("", "غير معروف") else s


def _extract_verse_text(schema: dict[str, Any]) -> str:
    verses = schema.get("verses")
    if isinstance(verses, list) and verses:
        lines = []
        for v in verses:
            s1 = str(v.get("shatr_1") or "").strip()
            s2 = str(v.get("shatr_2") or "").strip()
            pair = "\n".join(p for p in (s1, s2) if p)
            if pair:
                lines.append(pair)
        return "\n\n".join(lines)

    s1 = str(schema.get("shatr_1") or "").strip()
    s2 = str(schema.get("shatr_2") or "").strip()
    return "\n".join(p for p in (s1, s2) if p)


def build_friendly_reply(schema: dict[str, Any]) -> str:
    """Build natural Cairo-Egyptian reply text from upstream analysis schema."""
    is_broken = bool(schema.get("is_broken", False))
    poet = str(schema.get("poet_name") or "").strip()
    if poet == "غير معروف":
        poet = ""

    meter = _resolve_mapped(schema.get("poem_meter"), METER_EGY)
    era = _resolve_mapped(schema.get("era") if schema.get("era") is not None else schema.get("era_id"), ERA_MAP)
    theme = _resolve_mapped(schema.get("theme") if schema.get("theme") is not None else schema.get("theme_id"), THEME_MAP)
    note = str(schema.get("broken_reason") or schema.get("llm_note") or "").strip()
    has_verse = bool(_extract_verse_text(schema))

    if is_broken:
        msg = "خلي بالك، البيت ده فيه كسر في الوزن"
        if meter:
            msg += f" مع إنه قريب من بحر {meter}"
        if note:
            msg += f"، {note}"
        return msg + "."

    if meter and not (poet or era or theme):
        msg = f"أهلاً بيك! بص يا سيدي، البيت ده تمام أوي وموزون على بحر {meter}، بس معنديش تفاصيل عن الشاعر بتاعه."
        if note:
            msg += f" {note}."
        if has_verse:
            msg += " اسمعه معايا كده."
        return msg

    first = "أهلاً بيك! البيت ده تمام وموزون"
    if meter:
        first += f" على بحر {meter}"
    parts = [first]

    if poet and era:
        parts.append(f"وده للشاعر {poet} من {era}")
    elif poet:
        parts.append(f"وده للشاعر {poet}")
    elif era:
        parts.append(f"من {era}")
    if theme:
        parts.append(f"في غرض {theme}")

    reply = "، ".join(parts) + "."
    if note:
        reply += f" {note}."
    if has_verse:
        reply += " اسمعه معايا كده."
    return reply


def _bytes_to_segment(audio_bytes: bytes) -> AudioSegment:
    if audio_bytes[:4] == b"RIFF":
        return AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
    return AudioSegment.from_raw(
        io.BytesIO(audio_bytes), sample_width=2, frame_rate=24000, channels=1
    )


async def _tts(client: genai.Client, text: str, style: str, voice: str = "Charon") -> AudioSegment:
    for model in MODELS:
        try:
            interaction = await client.aio.interactions.create(
                model=model,
                input=[{
                    "type": "user_input",
                    "content": [{
                        "type": "text",
                        "text": text,
                        "annotations": [{
                            "type": "speech_metadata",
                            "style": style,
                        }],
                    }],
                }],
                response_format={"type": "audio"},
                generation_config={
                    "speech_config": [{"voice": voice}],
                },
            )
            raw = interaction.output_audio.data
            audio_bytes = base64.b64decode(raw) if isinstance(raw, str) else raw
            return _bytes_to_segment(audio_bytes)
        except Exception as e:
            codes = {
                getattr(e, "status_code", None),
                getattr(e, "code", None),
                getattr(getattr(e, "response", None), "status_code", None),
            }
            if 429 not in codes and "429" not in str(e):
                raise
            print(f"[TTS] {model} hit 429 rate limit, switching...", flush=True)
    raise RuntimeError("All TTS models hit rate limit (429). Wait ~60s and retry.")


def create_client(api_key: str | None = None, timeout_ms: int = 60_000) -> genai.Client:
    return genai.Client(
        api_key=api_key or _load_api_key(),
        http_options={
            "api_version": "v1beta",
            "timeout": timeout_ms,
            "retry_options": {"attempts": 1},
        },
    )


async def respond_with_tts(
    schema: dict[str, Any],
    out_dir: str | Path | None = None,
    client: genai.Client | None = None,
    voice: str | None = None,
    recite_if_broken: bool = False,
    output_format: str = "mp3",
) -> Path:
    """Synthesize Egyptian analysis + optional Fusha verse recitation and save to disk."""
    client = client or create_client()
    voice = voice or os.environ.get("TTS_VOICE", "Charon")
    out_path = Path(out_dir or os.environ.get("TTS_OUT_DIR", "tts_out")).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    reply_text = build_friendly_reply(schema)
    verse_text = _extract_verse_text(schema)
    should_recite = bool(verse_text) and (not bool(schema.get("is_broken", False)) or recite_if_broken)

    ext = output_format.lower().lstrip(".")
    key = hashlib.md5(
        f"{REPLY_STYLE}|{POEM_STYLE}|{reply_text}|{verse_text}|{should_recite}|{voice}|{ext}".encode("utf-8")
    ).hexdigest()[:12]
    out_file = out_path / f"reply_{key}.{ext}"
    if out_file.exists():
        return out_file

    audio = await _tts(client, reply_text, REPLY_STYLE, voice)
    if should_recite:
        verse_audio = await _tts(client, verse_text, POEM_STYLE, voice)
        audio = audio + AudioSegment.silent(800) + verse_audio

    export_kwargs = {"format": ext}
    if ext == "mp3":
        export_kwargs["bitrate"] = "192k"
    with open(out_file, "wb") as f:
        audio.export(f, **export_kwargs)
    return out_file


def respond_with_tts_sync(
    schema: dict[str, Any],
    out_dir: str | Path | None = None,
    client: genai.Client | None = None,
    voice: str | None = None,
    recite_if_broken: bool = False,
    output_format: str = "mp3",
) -> Path:
    """Synchronous wrapper for standard scripts/workers."""
    return asyncio.run(
        respond_with_tts(
            schema=schema,
            out_dir=out_dir,
            client=client,
            voice=voice,
            recite_if_broken=recite_if_broken,
            output_format=output_format,
        )
    )


async def _run_demo(case: str = "all") -> None:
    client = create_client()
    test_cases = [
        ("full_lookup", {
            "is_broken": False,
            "poet_name": "امرؤ القيس",
            "poem_meter": 1,
            "era_id": 5,
            "theme_id": 3,
            "shatr_1": "أَفَاطِمَ مَهْلاً بَعْضَ هَذَا التَّدَلُّلِ",
            "shatr_2": "وَإِنْ كُنْتِ قَدْ أَزْمَعْتِ صَرْمِي فَأَجْمِلِي",
        }),
        ("meter_only", {
            "is_broken": False,
            "poet_name": "غير معروف",
            "poem_meter": "الكامل",
            "era_id": 0,
            "theme_id": 0,
            "shatr_1": "وَإِذَا صَحَوْتُ فَمَا أُقَصِّرُ عَنْ نَدًى",
            "shatr_2": "وَكَمَا عَلِمْتِ شَمَائِلِي وَتَكَرُّمِي",
        }),
        ("broken_verse", {
            "is_broken": True,
            "poem_meter": 3,
            "broken_reason": "الشطر التاني فيه كلمة زيادة مبوظة التفعيلة",
            "shatr_1": "إِنَّ الثَّمَانِينَ وَبُلِّغْتَهَا",
            "shatr_2": "قَدْ أَحْوَجَتْ سَمْعِي إِلَى تَرْجُمَانْ",
        }),
    ]

    for name, schema in test_cases:
        if case != "all" and name != case:
            continue
        print(f"=== {name} ===", flush=True)
        print("Reply:", build_friendly_reply(schema), flush=True)
        out = await respond_with_tts(schema, client=client)
        print("Saved:", out, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bahr_Meter Arabic Poetry TTS CLI")
    parser.add_argument("--schema-json", type=str, help="Path to JSON file containing verse analysis schema")
    parser.add_argument("--out-dir", type=str, default=None, help="Output audio directory")
    parser.add_argument("--voice", type=str, default=None, help="Gemini TTS voice name (default: Charon)")
    parser.add_argument("--format", type=str, default="mp3", choices=["mp3", "wav"], help="Audio format")
    parser.add_argument("--recite-if-broken", action="store_true", help="Recite verse even if broken")
    parser.add_argument("--demo", action="store_true", help="Run built-in TTS demo")
    parser.add_argument("--case", type=str, default="all", choices=["all", "full_lookup", "meter_only", "broken_verse"], help="Run a single demo case to save RPM quota")
    args = parser.parse_args()

    if args.demo or not args.schema_json:
        asyncio.run(_run_demo(case=args.case))
        return

    schema = json.loads(Path(args.schema_json).read_text(encoding="utf-8"))
    out = respond_with_tts_sync(
        schema=schema,
        out_dir=args.out_dir,
        voice=args.voice,
        recite_if_broken=args.recite_if_broken,
        output_format=args.format,
    )
    print(out)


if __name__ == "__main__":
    main()
