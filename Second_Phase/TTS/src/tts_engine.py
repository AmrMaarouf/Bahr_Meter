"""
Docker-ready Arabic Poetry TTS engine for Bahr_Meter ("بُرَعِي" / Burai).

Owns ALL spoken Egyptian Arabic persona replies, full non-poetry diacritization
(meters, 63 tafeelah feet, eras, themes, poets, and schema wording), welcome greeting,
episode closing prompt, and calm Classical Arabic verse recitation via Gemini TTS.
"""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import re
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

METER_EGY_TTS: dict[int, str] = {
    1: "الطَّوِيل",
    2: "الْمَدِيد",
    3: "الْبَسِيط",
    4: "الْوَافِر",
    5: "الْكَامِل",
    6: "الْهَزَج",
    7: "الرَّجَز",
    8: "الرَّمَل",
    9: "السَّرِيع",
    10: "الْمُنْسَرِح",
    11: "الْخَفِيف",
    12: "الْمُضَارِع",
    13: "الْمُقْتَضَب",
    14: "الْمُجْتَثّ",
    15: "الْمُتَقَارِب",
    16: "الْمُتَدَارَك",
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

ERA_MAP_TTS: dict[int, str] = {
    0: "غَيْرُ مَعْرُوف",
    1: "الْعَصْرِ الْأُمَوِيِّ",
    2: "الْعَصْرِ الْأَنْدَلُسِيِّ",
    3: "الْعَصْرِ الْأَيُّوبِيِّ",
    4: "الْعَصْرِ الْإِسْلَامِيِّ",
    5: "الْعَصْرِ الْجَاهِلِيِّ",
    6: "الْعَصْرِ الْحَدِيثِ",
    7: "الْعَصْرِ الْعَبَّاسِيِّ",
    8: "الْعَصْرِ الْعُثْمَانِيِّ",
    9: "الْعَصْرِ الْفَاطِمِيِّ",
    10: "الْعَصْرِ الْمَمْلُوكِيِّ",
    11: "عَصْرِ الْمُخَضْرَمِينَ",
    12: "الْمَغْرِبِ وَالْأَنْدَلُسِ",
    13: "عَصْرِ بَيْنَ الدَّوْلَتَيْنِ",
    14: "عَصْرِ مَا قَبْلَ الْإِسْلَامِ",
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

THEME_MAP_TTS: dict[int, str] = {
    0: "غَيْرُ مَعْرُوف",
    1: "قَصِيدَةِ اعْتِذَار",
    2: "قَصِيدَةِ الْأَنَاشِيد",
    3: "قَصِيدَةِ الْمُعَلَّقَات",
    4: "قَصِيدَةٍ حَزِينَة",
    5: "قَصِيدَةٍ دِينِيَّة",
    6: "قَصِيدَةِ ذَمّ",
    7: "قَصِيدَةِ رِثَاء",
    8: "قَصِيدَةٍ رُومَانْسِيَّة",
    9: "قَصِيدَةٍ سِيَاسِيَّة",
    10: "قَصِيدَةِ شَوْق",
    11: "قَصِيدَةٍ عَامَّة",
    12: "قَصِيدَةِ عِتَاب",
    13: "قَصِيدَةِ غَزَل",
    14: "قَصِيدَةِ فِرَاق",
    15: "قَصِيدَةٍ قَصِيرَة",
    16: "قَصِيدَةِ مَدْح",
    17: "قَصِيدَةِ هِجَاء",
    18: "قَصِيدَةٍ وَطَنِيَّة",
}

# Exact diacritized pronunciations for all 63 feet in Final_Data/Guides/foot_to_bits.parquet
TAFEELAH_TTS_MAP: dict[str, str] = {
    "فعولنْ": "فَعُولُنْ",
    "مفاعيلنْ": "مَفَاعِيلُنْ",
    "مفاعلنْ": "مَفَاعِلُنْ",
    "مفاعي": "مَفَاعِي",
    "فعول": "فَعُولُ",
    "مفاعيل": "مَفَاعِيلُ",
    "عولنْ": "عُولُنْ",
    "عول": "عُولُ",
    "فاعلاتنْ": "فَاعِلَاتُنْ",
    "فاعلنْ": "فَاعِلُنْ",
    "فعلنْ": "فَعِلُنْ",
    "فعلاتنْ": "فَعِلَاتُنْ",
    "فاعلات": "فَاعِلَاتُ",
    "فاعلا": "فَاعِلَا",
    "فاعلاتْ": "فَاعِلَاتْ",
    "فعلا": "فَعِلَا",
    "مسْتفْعلنْ": "مُسْتَفْعِلُنْ",
    "فاعلْ": "فَاعِلْ",
    "متفْعلنْ": "مُتَفْعِلُنْ",
    "مسْتعلنْ": "مُسْتَعِلُنْ",
    "متعلنْ": "مُتَعِلُنْ",
    "مسْتفْعلانْ": "مُسْتَفْعِلَانْ",
    "مسْتفْعلْ": "مُسْتَفْعِلْ",
    "متفْعلْ": "مُتَفْعِلْ",
    "مفاعلتنْ": "مُفَاعَلَتُنْ",
    "مفاعلْ": "مَفَاعِلْ",
    "مفاعلْتنْ": "مَفَاعِلْتُنْ",
    "متفاعلنْ": "مُتَفَاعِلُنْ",
    "متْفاعلنْ": "مُتْفَاعِلُنْ",
    "متفاعلْ": "مُتَفَاعِلْ",
    "متْفاعلْ": "مُتْفَاعِلْ",
    "متْفا": "مُتْفَا",
    "متْفعلنْ": "مُتْفَعِلُنْ",
    "متفا": "مُتَفَا",
    "متفاعلانْ": "مُتَفَاعِلَانْ",
    "متْفاعلانْ": "مُتْفَاعِلَانْ",
    "متفاعلنْتنْ": "مُتَفَاعِلُنْتُنْ",
    "متْفاعلنْتنْ": "مُتْفَاعِلُنْتُنْ",
    "فعلاتْ": "فَعِلَاتْ",
    "فعلات": "فَعِلَاتُ",
    "فاعلاتانْ": "فَاعِلَاتَانْ",
    "مفْعلا": "مَفْعُلَا",
    "مفْعو": "مَفْعُو",
    "مفْعلاتْ": "مَفْعُلَاتْ",
    "معلا": "مَعْلَا",
    "مفْعولاتْ": "مَفْعُولَاتْ",
    "مفْعولا": "مَفْعُولَا",
    "مفْعولات": "مَفْعُولَاتُ",
    "معولات": "مَعُولَاتُ",
    "مفْعلات": "مَفْعُلَاتُ",
    "معلات": "مَعْلَاتُ",
    "مسْتفْع لنْ": "مُسْتَفْعِلُنْ",
    "فالاتنْ": "فَالَاتُنْ",
    "متفْع لنْ": "مُتَفْعِلُنْ",
    "مسْتفْع ل": "مُسْتَفْعِلُ",
    "متفْع لْ": "مُتَفْعِلْ",
    "فاع لاتنْ": "فَاعِلَاتُنْ",
    "فعو": "فَعُو",
    "فعولْ": "فَعُولْ",
    "فعْ": "فَعْ",
    "فالنْ": "فَالُنْ",
    "فاعلانْ": "فَاعِلَانْ",
    "فعلنْتنْ": "فَعِلُنْتُنْ",
}

_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")

# Common classical & modern poet names diacritized cleanly for TTS
POET_TTS_MAP: dict[str, str] = {
    "امرؤ القيس": "امْرُؤُ الْقَيْسِ",
    "أحمد شوقي": "أَحْمَدُ شَوْقِي",
    "احمد شوقي": "أَحْمَدُ شَوْقِي",
    "المتنبي": "الْمُتَنَبِّي",
    "أبو الطيب المتنبي": "أَبُو الطَّيِّبِ الْمُتَنَبِّي",
    "عنترة بن شداد": "عَنْتَرَةُ بْنُ شَدَّادٍ",
    "طرفة بن العبد": "طَرَفَةُ بْنُ الْعَبْدِ",
    "زهير بن أبي سلمى": "زُهَيْرُ بْنُ أَبِي سُلْمَى",
    "لبيد بن ربيعة": "لَبِيدُ بْنُ رَبِيعَةَ",
    "عمرو بن كلثوم": "عَمْرُو بْنُ كُلْثُومٍ",
    "الحارث بن حلزة": "الْحَارِثُ بْنُ حِلِّزَةَ",
    "أبو تمام": "أَبُو تَمَّامٍ",
    "البحتري": "الْبُحْتُرِيُّ",
    "أبو العلاء المعري": "أَبُو الْعَلَاءِ الْمَعَرِّيُّ",
    "أبو فراس الحمداني": "أَبُو فِرَاسٍ الْحَمْدَانِيُّ",
    "ابن زيدون": "ابْنُ زَيْدُونَ",
    "حافظ إبراهيم": "حَافِظُ إِبْرَاهِيمَ",
    "محمود سامي البارودي": "مَحْمُودُ سَامِي الْبَارُودِيُّ",
    "نزار قباني": "نِزَارُ قَبَّانِي",
    "محمود درويش": "مَحْمُودُ دَرْوِيش",
    "بدر شاكر السياب": "بَدْرُ شَاكِرٍ السَّيَّابُ",
    "جبران خليل جبران": "جُبْرَانُ خَلِيلُ جُبْرَان",
    "إيليا أبو ماضي": "إِيلِيَّا أَبُو مَاضِي",
    "أبو القاسم الشابي": "أَبُو الْقَاسِمِ الشَّابِّيُّ",
    "الشافعي": "الْإِمَامُ الشَّافِعِيُّ",
    "حسان بن ثابت": "حَسَّانُ بْنُ ثَابِتٍ",
    "الخنساء": "الْخَنْسَاءُ",
    "جرير": "جَرِيرٌ",
    "الفرزدق": "الْفَرَزْدَقُ",
    "بشار بن برد": "بَشَّارُ بْنُ بُرْدٍ",
    "أبو نواس": "أَبُو نُوَاسٍ",
    "ابن الفارض": "ابْنُ الْفَارِضِ",
    "رابعة العدوية": "رَابِعَةُ الْعَدَوِيَّةُ",
    "قيس بن الملوح": "قَيْسُ بْنُ الْمُلَوَّحِ",
    "جميل بثينة": "جَمِيلُ بُثَيْنَةَ",
    "عمر بن أبي ربيعة": "عُمَرُ بْنُ أَبِي رَبِيعَةَ",
    "العباس بن الأحنف": "الْعَبَّاسُ بْنُ الْأَحْنَفِ",
    "الأعشى": "الْأَعْشَى",
    "النابغة الذبياني": "النَّابِغَةُ الذُّبْيَانِيُّ",
}

GREETING_TEXT_TTS = (
    "السَّلَامُ عَلَيْكُمْ، إِزَّيَّك؟ أَنَا بُرَعِي، وَدَه مَشْرُوعُ أَرْوَاحِ الْمَعَانِي، "
    "اللِّي بِيِسْمَعِ الشِّعْرَ الْعَرَبِيَّ وَيِقْطَعُه عَرُوضِيّاً وَيِحَدِّدِ الْبَحْرَ وَالتَّفْعِيلَاتِ وَيِكْشِفِ الْكَسْرَ لَوْ مَوْجُود. "
    "اعْتَبِرْنِي صَاحْبَك دِلْوَقْتِي، وَقُولِّي أَيَّ بَيْت إِنْتَ عَايِز تَعْرِف وَزْنُه أَوْ تَعْرِف هُوَ مَكْسُور أَسَاساً وَلَّا لَأ، "
    "وَلَوْ مِش مَكْسُور وَلَقِيتُه عِنْدِي فِي الدَّاتَا سِتْ هَحَاوِل أَجِيبْلَك كُلّ الْمَعْلُومَات اللِّي عِنْدِي عَلَيْه، "
    "وَحَتَّى لَوْ فِيه تَفْعِيلَة مَكْسُورَة هَقْتَرِح عَلَيْك كَلِمَات تِظْبُطِ الْوَزْنَ وَتِحَافِظ عَلَى الْمَعْنَى."
)

EPISODE_OUTRO_TTS = "هَا، عِنْدَك أَبْيَات تَانِي حَابِّب نِشُوفْهَا سَوَا؟ قُولِّي."

REPLY_STYLE = (
    "شاب مصري من القاهرة بيتكلم باللهجة المصرية القاهرية الطبيعية، "
    "بنبرة ثابتة وهادئة وودودة وإيقاع متزن، كأنه بيكلم صاحبه في قعدة عادية، "
    "ويلتزم بنطق كل كلمة بالتشكيل المكتوب عليها بدقة تامة"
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


def _plain_ar(text: str) -> str:
    return " ".join(_AR_DIACRITICS_RE.sub("", str(text or "")).split())


def diacritize_tafeelah(foot: str) -> str:
    """Return fully diacritized pronunciation of a prosodic tafeelah foot."""
    raw = " ".join(str(foot or "").split())
    if not raw:
        return ""
    if raw in TAFEELAH_TTS_MAP:
        return TAFEELAH_TTS_MAP[raw]
    raw_plain = _plain_ar(raw).replace(" ", "")
    for k, v in TAFEELAH_TTS_MAP.items():
        if _plain_ar(k).replace(" ", "") == raw_plain:
            return v
    return raw.replace(" ", "")


def format_tafeelah_tts(tafeelah: dict[str, Any] | None) -> str:
    """Format tafeelah feet with full diacritics for natural Arabic TTS speech."""
    if not tafeelah:
        return ""
    s1 = [diacritize_tafeelah(f) for f in (tafeelah.get("shatr_1_feet") or []) if f]
    s2 = [diacritize_tafeelah(f) for f in (tafeelah.get("shatr_2_feet") or []) if f]
    if s1 and s2:
        if s1 == s2:
            return " ".join(s1) + " فِي كُلِّ شَطْر"
        return f"الشَّطْرُ الْأَوَّلُ: {' '.join(s1)}، وَالشَّطْرُ التَّانِي: {' '.join(s2)}"
    feet = [diacritize_tafeelah(f) for f in (tafeelah.get("expected_feet") or tafeelah.get("feet") or s1 or s2) if f]
    if feet:
        return " ".join(feet)
    by_m = tafeelah.get("by_meter") or []
    if by_m:
        parts = []
        for entry in by_m[:2]:
            name = diacritize_meter(entry.get("meter_id") or entry.get("meter_ar"))
            f_list = [diacritize_tafeelah(f) for f in (entry.get("shatr_1_feet") or entry.get("shatr_2_feet") or []) if f]
            if f_list:
                f_txt = " ".join(f_list)
                parts.append(f"عَلَى بَحْرِ {name}: {f_txt}" if name else f_txt)
        return "، أَوْ ".join(parts)
    return ""


def diacritize_meter(value: Any) -> str:
    """Return full diacritized Arabic meter name from meter_id or Arabic name."""
    if value is None:
        return ""
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        return METER_EGY_TTS.get(int(str(value).strip()), "")
    s = str(value).strip()
    if not s or s == "غير معروف":
        return ""
    s_plain = _plain_ar(s)
    for mid, plain_name in METER_EGY.items():
        if _plain_ar(plain_name) == s_plain:
            return METER_EGY_TTS[mid]
    return s


def diacritize_poet(name: Any) -> str:
    """Return diacritized poet name for clear TTS pronunciation."""
    raw = " ".join(str(name or "").split())
    if not raw or raw == "غير معروف":
        return ""
    if raw in POET_TTS_MAP:
        return POET_TTS_MAP[raw]
    plain = _plain_ar(raw)
    for k, v in POET_TTS_MAP.items():
        if _plain_ar(k) == plain:
            return v
    # If already contains diacritics from upstream, preserve it
    if _AR_DIACRITICS_RE.search(raw):
        return raw
    # Light grammatical prefix normalization for unseen classical names
    tokens = []
    for tok in raw.split():
        if tok == "بن":
            tokens.append("بْنِ")
        elif tok == "ابن":
            tokens.append("ابْنُ")
        elif tok == "أبو":
            tokens.append("أَبُو")
        elif tok == "أبي":
            tokens.append("أَبِي")
        elif tok == "عبد":
            tokens.append("عَبْدُ")
        else:
            tokens.append(tok)
    return " ".join(tokens)


def build_greeting_schema() -> dict[str, Any]:
    """Return the watch-startup greeting schema for Burai ("بُرَعِي")."""
    return {
        "case": "greeting",
        "is_broken": False,
        "end_episode": False,
        "shatr_1": "",
        "shatr_2": "",
        "reply_override": GREETING_TEXT_TTS,
    }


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
        # Match plain form against lookup values if caller passed Arabic name string
        s_plain = _plain_ar(s)
        for k, v in lookup.items():
            if _plain_ar(v) == s_plain or _plain_ar(ERA_MAP.get(k, "")) == s_plain or _plain_ar(THEME_MAP.get(k, "")) == s_plain:
                s = v
                break
    return "" if s in ("", "غير معروف", "غَيْرُ مَعْرُوف") else s


def _extract_verse_text(schema: dict[str, Any]) -> str:
    if schema.get("suppress_recitation"):
        return ""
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


def _format_near_miss_tts_reply(schema: dict[str, Any]) -> str:
    """Build fully diacritized Egyptian Arabic repair reply for 1-meter or 2-meter near_miss."""
    repairs = schema.get("repairs_by_meter") or []
    s1 = str(schema.get("shatr_1") or "").strip()
    s2 = str(schema.get("shatr_2") or "").strip()
    orig_bayt = f"{s1} / {s2}" if s1 and s2 else (s1 or s2)

    def _repaired_bayt(r: dict[str, Any]) -> str:
        rep_shatrs = r.get("repaired_shatrs") or []
        cand_s = rep_shatrs[0] if rep_shatrs else None
        if not cand_s:
            return orig_bayt
        if r.get("shatr_index") == 1:
            return f"{cand_s} / {s2}"
        return f"{s1} / {cand_s}"

    if not repairs:
        reason = str(schema.get("broken_reason") or "").strip()
        return reason or f"خَلِّي بَالَك، الْبَيْت دَه مَكْسُور فِي تَفْعِيلَة وَاحِدَة: {orig_bayt}."

    if len(repairs) == 1:
        r = repairs[0]
        meter = diacritize_meter(r.get("meter_id") or r.get("meter_ar")) or "الْمُقْتَرَح"
        bw = r.get("broken_word") or "الْمَوْضِعِ الْمَكْسُورِ"
        tf = diacritize_tafeelah(r.get("expected_tafeelah") or "") or "التَّفْعِيلَةِ الْمَطْلُوبَةِ"
        sugs = r.get("suggested_words") or []
        sugs_txt = " أَوْ ".join(f"«{w}»" for w in sugs[:5]) if sugs else "كَلِمَةٍ بَدِيلَةٍ مُنَاسِبَةٍ"
        best_w = sugs[0] if sugs else ""
        spill_note = (
            " (وَبِمَا إِنَّهَا مُتَدَاخِلَة مَعَ التَّفْعِيلَة اللِّي جَنْبَهَا، فَالتَّبْدِيل لَازِم يِكُون لِلْكَلِمَة كُلَّهَا بِالْكَامِل)"
            if r.get("spills_across_feet")
            else ""
        )
        mod_bayt = _repaired_bayt(r)
        return (
            f"خَلِّي بَالَك، الْبَيْت دَه أَغْلَبُ وَزْنُه عَلَى بَحْرِ {meter}، بَسّ كَلِمَة «{bw}» اللِّي عَلَى تَفْعِيلَة «{tf}» مَكْسُورَة{spill_note}. "
            f"بَقْتَرِح عَلَيْك كَلِمَات زَيّ: {sugs_txt}، وَدُول هَيَحَافْظُوا عَلَى نَفْسِ الْمَعْنَى وَعَلَى بَحْرِ {meter}. "
            f"فَالْبَيْت اللِّي قُلْتُه كَان: {orig_bayt}. "
            f"وَبَعْد التَّعْدِيل بِكَلِمَة «{best_w}» عَلَى بَحْرِ {meter} هَيِكُون: {mod_bayt}."
        )

    r1, r2 = repairs[0], repairs[1]
    m1 = diacritize_meter(r1.get("meter_id") or r1.get("meter_ar")) or "الْأَوَّل"
    m2 = diacritize_meter(r2.get("meter_id") or r2.get("meter_ar")) or "التَّانِي"
    bw1 = r1.get("broken_word") or "الْكَلِمَة الْأُولَى"
    bw2 = r2.get("broken_word") or bw1
    tf1 = diacritize_tafeelah(r1.get("expected_tafeelah") or "") or "التَّفْعِيلَة الْمَطْلُوبَة"
    tf2 = diacritize_tafeelah(r2.get("expected_tafeelah") or "") or tf1
    sugs1 = r1.get("suggested_words") or []
    sugs2 = r2.get("suggested_words") or []
    s1_txt = " أَوْ ".join(f"«{w}»" for w in sugs1[:3]) if sugs1 else "كَلِمَة مُنَاسِبَة"
    s2_txt = " أَوْ ".join(f"«{w}»" for w in sugs2[:3]) if sugs2 else "كَلِمَة مُنَاسِبَة"
    mod1 = _repaired_bayt(r1)
    mod2 = _repaired_bayt(r2)
    return (
        f"خَلِّي بَالَك، الْبَيْت دَه مَكْسُور فِي تَفْعِيلَة وَاحِدَة بَسّ، وَمُمْكِن يِمْشِي عَلَى بَحْرِ {m1} أَوْ بَحْرِ {m2}. "
        f"عَلَى الِاخْتِيَارِ الْأَوَّل (بَحْرِ {m1}): كَلِمَة «{bw1}» اللِّي عَلَى تَفْعِيلَة «{tf1}» مَكْسُورَة، وَبَقْتَرِح عَلَيْك {s1_txt} عَشَان تِحَافِظ عَلَى نَفْسِ الْمَعْنَى وَعَلَى بَحْرِ {m1}. "
        f"أَمَّا عَلَى الِاخْتِيَارِ التَّانِي (بَحْرِ {m2}): كَلِمَة «{bw2}» اللِّي عَلَى تَفْعِيلَة «{tf2}» مَكْسُورَة، وَبَقْتَرِح عَلَيْك {s2_txt} لَوْ عَايْزُه عَلَى بَحْرِ {m2}. "
        f"فَالْبَيْت اللِّي قُلْتُه كَان: {orig_bayt}. "
        f"وَبَعْد التَّعْدِيل لَوْ عَايْزُه عَلَى بَحْرِ {m1} هَيِكُون: {mod1}. "
        f"وَلَوْ هَتِخْتَار الِاحْتِمَالَ التَّانِي عَلَى بَحْرِ {m2} هَيِكُون: {mod2}."
    )


def build_friendly_reply(schema: dict[str, Any]) -> str:
    """Build natural Cairo-Egyptian diacritized reply text from upstream analysis schema."""
    override = str(schema.get("reply_override") or "").strip()
    if override:
        return override

    case = str(schema.get("case") or "").strip()

    if case == "greeting":
        return GREETING_TEXT_TTS

    if case == "case_1_dataset_confirm":
        s1 = str(schema.get("shatr_1") or "").strip()
        s2 = str(schema.get("shatr_2") or "").strip()
        return (
            f"أَهْلاً بِيك! لَقِيتِ الْبَيْت دَه عِنْدَنَا فِي قَاعِدَةِ الْبَيَانَات، هُوَ دَه الْبَيْت اللِّي إِنْتَ تَقْصُدُه؟ "
            f"{s1}، {s2}. قُولِّي آه لَوْ هُوَ، أَوْ لَأ لَوْ تَقْصُد بَيْت تَانِي."
        )

    if case == "case_1_dataset_confirmed":
        meter = diacritize_meter(schema.get("poem_meter") or schema.get("meter_ar")) or "غَيْرُ مُحَدَّد"
        poet = diacritize_poet(schema.get("poet_name"))
        era = _resolve_mapped(schema.get("era_id") if schema.get("era_id") is not None else schema.get("era"), ERA_MAP_TTS)
        theme = _resolve_mapped(schema.get("theme_id") if schema.get("theme_id") is not None else schema.get("theme"), THEME_MAP_TTS)
        tf_txt = format_tafeelah_tts(schema.get("tafeelah"))
        parts = [f"أَيْوَة تَمَام! الْبَيْت دَه لَقِينَاه عِنْدَنَا فِي قَاعِدَةِ الْبَيَانَات، وَمَوْزُون عَلَى بَحْرِ {meter}"]
        if tf_txt:
            parts.append(f"وَتَفْعِيلَتُه هِيَ: {tf_txt}")
        if poet:
            parts.append(f"وَدَه لِلشَّاعِرِ {poet}")
        if era:
            parts.append(f"مِنَ {era}")
        if theme:
            parts.append(f"فِي غَرَضِ {theme}")
        return "، ".join(parts) + ". اسْمَعِ الْبَيْت مَعَايَا كِدَه."

    if case == "case_2_unseen_single_meter":
        meter = diacritize_meter(schema.get("poem_meter") or schema.get("meter_ar")) or "غَيْرُ مُحَدَّد"
        tf_txt = format_tafeelah_tts(schema.get("tafeelah"))
        msg = f"الْبَيْت دَه مِش فِي قَاعِدَةِ الْبَيَانَات، لَكِن وَزَنَّاه وَلَقِينَاه سَلِيم وَمَوْزُون عَلَى بَحْرِ {meter}"
        if tf_txt:
            msg += f"، وَتَفْعِيلَتُه هِيَ: {tf_txt}"
        return msg + ". اسْمَعُه مَعَايَا كِدَه."

    if case == "case_3_multi_meter_ask_next":
        meters = schema.get("candidate_meters") or []
        names = " وَ ".join(f"بَحْرِ {diacritize_meter(m)}" for m in meters if diacritize_meter(m))
        if not names:
            names = diacritize_meter(schema.get("meter_ar")) or "أَكْثَرِ مِنْ بَحْر"
        tf_txt = format_tafeelah_tts(schema.get("tafeelah"))
        tf_part = f" ({tf_txt})" if tf_txt else ""
        turn_n = int(schema.get("turn_index") or 1)
        if turn_n <= 1:
            return (
                f"الْبَيْت دَه سَلِيم وَمَوْزُون، بَسّ تَفْعِيلَتُه تِنْفَع عَلَى أَكْتَر مِنْ بَحْر وَهُمَّا: {names}{tf_part}. "
                f"مِنْ فَضْلَك هَاتْلِي بَيْت تَانِي مِنْ نَفْسِ الْقَصِيدَة عَشَان نِعْمِل تَقَاطُع وَنِحَدِّدِ الْبَحْر بِالظَّبْط."
            )
        return (
            f"لِسَّة الْأَبْيَات بِتَتَقَاطَع عَلَى أَكْتَر مِنْ احْتِمَال: {names}. "
            "مِنْ فَضْلَك هَاتْلِي بَيْت كَمَان مِنْ نَفْسِ الْقَصِيدَة عَشَان نِحَدِّد بَحْر وَاحِد بِالظَّبْط."
        )

    if case == "case_3_intersection_resolved":
        meter = diacritize_meter(schema.get("poem_meter") or schema.get("meter_ar")) or "غَيْرُ مُحَدَّد"
        tf_txt = format_tafeelah_tts(schema.get("tafeelah"))
        msg = f"تَمَام! بَعْد مَا عَمَلْنَا تَقَاطُع بَيْنِ الْأَبْيَات، اتْأَكِّدْنَا إِنَّ الْقَصِيدَة عَلَى بَحْرِ {meter}"
        if tf_txt:
            msg += f"، وَتَفْعِيلَتْهَا هِيَ: {tf_txt}"
        return msg + ". اسْمَعِ الْأَبْيَات مَعَايَا كِدَه."

    if case in ("case_4_near_miss_1_meter", "case_4_near_miss_2_meters"):
        return _format_near_miss_tts_reply(schema)

    if case == "case_5_broken_multi_tafeelah":
        return "خَلَاص، مِش هَيِنْفَع، الْبَيْت دَه مَكْسُور فِي أَكْتَر مِنْ تَفْعِيلَة وَمِش مَاشِي عَلَى أَيِّ بَحْر مِنَ الْبُحُور."

    if case == "case_5_meter_mismatch":
        return "الْأَبْيَات دِي مِش مَاشْيَة عَلَى نَفْسِ الْبَحْر مَعَ بَعْض، فَمِش قَادْرِين نِجَمَّعْهَا فِي بَحْر وَاحِد."

    # Legacy / generic schema path (backward-compatible with existing TTS unit tests)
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
    last_err: Exception | None = None
    for model in MODELS:
        try:
            interaction = await asyncio.wait_for(
                client.aio.interactions.create(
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
                ),
                timeout=45.0,
            )
            raw = interaction.output_audio.data
            audio_bytes = base64.b64decode(raw) if isinstance(raw, str) else raw
            return _bytes_to_segment(audio_bytes)
        except asyncio.TimeoutError as e:
            last_err = e
            print(f"[TTS] {model} timed out (45s), switching...", flush=True)
            continue
        except Exception as e:
            last_err = e
            codes = {
                getattr(e, "status_code", None),
                getattr(e, "code", None),
                getattr(getattr(e, "response", None), "status_code", None),
            }
            if 429 not in codes and "429" not in str(e):
                raise
            print(f"[TTS] {model} hit 429 rate limit, switching...", flush=True)
    raise RuntimeError(f"All TTS models failed/rate-limited (429/timeout): {last_err}")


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
    """Synthesize Egyptian analysis + optional Fusha verse recitation + optional episode outro."""
    client = client or create_client()
    voice = voice or os.environ.get("TTS_VOICE", "Charon")
    out_path = Path(out_dir or os.environ.get("TTS_OUT_DIR", "tts_out")).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    reply_text = build_friendly_reply(schema)
    verse_text = _extract_verse_text(schema)
    should_recite = bool(verse_text) and (not bool(schema.get("is_broken", False)) or recite_if_broken)
    end_episode = bool(schema.get("end_episode", False))
    outro_text = EPISODE_OUTRO_TTS if end_episode else ""

    # If not reciting a poem, append the closing question smoothly inside the single reply call
    spoken_reply = reply_text if (should_recite or not outro_text) else f"{reply_text} {outro_text}"

    ext = output_format.lower().lstrip(".")
    key = hashlib.md5(
        f"{REPLY_STYLE}|{POEM_STYLE}|{spoken_reply}|{verse_text}|{should_recite}|{outro_text}|{voice}|{ext}".encode("utf-8")
    ).hexdigest()[:12]
    out_file = out_path / f"reply_{key}.{ext}"
    if out_file.exists():
        return out_file

    audio = await _tts(client, spoken_reply, REPLY_STYLE, voice)
    if should_recite:
        verse_audio = await _tts(client, verse_text, POEM_STYLE, voice)
        audio = audio + AudioSegment.silent(800) + verse_audio
        if outro_text:
            outro_audio = await _tts(client, outro_text, REPLY_STYLE, voice)
            audio = audio + AudioSegment.silent(700) + outro_audio

    audio = audio + AudioSegment.silent(400)
    export_kwargs = {"format": ext}
    if ext == "mp3":
        export_kwargs["bitrate"] = "192k"
    try:
        with open(out_file, "wb") as f:
            audio.export(f, **export_kwargs)
        return out_file
    except (OSError, FileNotFoundError):
        if ext == "wav":
            raise
        wav_file = out_file.with_suffix(".wav")
        with open(wav_file, "wb") as f:
            audio.export(f, format="wav")
        return wav_file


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
        ("greeting", build_greeting_schema()),
        ("full_lookup", {
            "case": "case_1_dataset_confirmed",
            "end_episode": True,
            "is_broken": False,
            "poet_name": "امرؤ القيس",
            "poem_meter": 1,
            "era_id": 5,
            "theme_id": 3,
            "shatr_1": "أَفَاطِمَ مَهْلاً بَعْضَ هَذَا التَّدَلُّلِ",
            "shatr_2": "وَإِنْ كُنْتِ قَدْ أَزْمَعْتِ صَرْمِي فَأَجْمِلِي",
        }),
        ("meter_only", {
            "case": "case_2_unseen_single_meter",
            "end_episode": True,
            "is_broken": False,
            "poet_name": "غير معروف",
            "poem_meter": "الكامل",
            "era_id": 0,
            "theme_id": 0,
            "shatr_1": "وَإِذَا صَحَوْتُ فَمَا أُقَصِّرُ عَنْ نَدًى",
            "shatr_2": "وَكَمَا عَلِمْتِ شَمَائِلِي وَتَكَرُّمِي",
        }),
        ("broken_verse", {
            "case": "case_5_broken_multi_tafeelah",
            "end_episode": True,
            "is_broken": True,
            "poem_meter": None,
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
    parser = argparse.ArgumentParser(description="Bahr_Meter Arabic Poetry TTS CLI (Burai)")
    parser.add_argument("--schema-json", type=str, help="Path to JSON file containing verse analysis schema")
    parser.add_argument("--greeting", action="store_true", help="Speak Burai's watch-startup greeting")
    parser.add_argument("--out-dir", type=str, default=None, help="Output audio directory")
    parser.add_argument("--voice", type=str, default=None, help="Gemini TTS voice name (default: Charon)")
    parser.add_argument("--format", type=str, default="mp3", choices=["mp3", "wav"], help="Audio format")
    parser.add_argument("--recite-if-broken", action="store_true", help="Recite verse even if broken")
    parser.add_argument("--demo", action="store_true", help="Run built-in TTS demo")
    parser.add_argument("--case", type=str, default="all", choices=["all", "greeting", "full_lookup", "meter_only", "broken_verse"], help="Run a single demo case to save RPM quota")
    args = parser.parse_args()

    if args.greeting:
        schema = build_greeting_schema()
        print("Reply:", build_friendly_reply(schema), flush=True)
        out = respond_with_tts_sync(schema=schema, out_dir=args.out_dir, voice=args.voice, output_format=args.format)
        print(out)
        return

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
