"""
وزن البحور — Dual-Screen Real-Time Server & AWS Bridge
---------------------------------------------------
Serves:
  - /           : Launcher Portal
  - /phone      : Mobile Companion (Bor'i animated + mic WAV recorder + lip-sync TTS)
  - /dashboard  : Laptop Live Pipeline Visualizer (vintage parchment + typewriter + library)
  - /ws         : Real-time WebSocket hub syncing /phone and /dashboard across networks
  - /api/*      : AWS https://13.62.191.247 proxy + runtime API key config + Demo Mode
"""
import asyncio
import base64
import hashlib
import io
import json
import os
import re
import ssl
import time
import wave
from pathlib import Path
from typing import Any

from aiohttp import ClientSession, ClientTimeout, TCPConnector, WSMsgType, web

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
ROOT_DIR = WEB_DIR.parent
DEMO_AUDIO_DIR = ROOT_DIR / "Second_Phase" / "TTS" / "example"
LOCAL_TTS_DIR = WEB_DIR / "tts_cache"

# Exact Burai ("بُرَعِي") voice & prompts from Second_Phase/TTS/src/tts_engine.py
BURAI_REPLY_STYLE = (
    "شاب مصري من القاهرة بيتكلم باللهجة المصرية القاهرية الطبيعية، "
    "بنبرة ثابتة وهادئة وودودة وإيقاع متزن، كأنه بيكلم صاحبه في قعدة عادية، "
    "ويلتزم بنطق كل كلمة بالتشكيل المكتوب عليها بدقة تامة"
)
BURAI_POEM_STYLE = (
    "ألقِ هذا البيت من الشعر العربي الفصيح بصوت رجولي دافئ وحنون، "
    "بطبقة صوت متوسطة تميل للعمق من غير خشونة ولا همس، "
    "ونبرة صافية ونقية ومخارج حروف واضحة. "
    "إيقاع هادئ بين البطيء والمتوسط بشرط أن يقال الشطر بدون تقطيع في النصف، بشاعرية رقيقة وحنين خفيف "
    "وكأن في الصوت ابتسامة صغيرة مطمئنة، من غير مبالغة أو تمثيل. "
    "حافظ على نفس النبرة والسرعة من أول كلمة لآخر كلمة، "
    "والتزم بنطق كل كلمة بحروفها وتشكيلها المكتوب تماماً دون إضافة أي حرف أو تاء غير مكتوبة"
)
BURAI_TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")

METER_MAP = {
    1: "الطويل", 2: "المديد", 3: "البسيط", 4: "الوافر",
    5: "الكامل", 6: "الهزج", 7: "الرجز", 8: "الرمل",
    9: "السريع", 10: "المنسرح", 11: "الخفيف", 12: "المضارع",
    13: "المقتضب", 14: "المجتث", 15: "المتقارب", 16: "المتدارك",
}


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        val = v.strip().strip('"').strip("'")
        if val:
            values[k.strip()] = val
    return values


def load_initial_config() -> tuple[str, str, list[str], str]:
    env_map: dict[str, str] = {}
    env_map.update(_load_env_file(ROOT_DIR / ".env"))
    env_map.update(_load_env_file(WEB_DIR / ".env"))
    api_base = os.environ.get("BAHR_API_BASE") or env_map.get("BAHR_API_BASE") or "https://13.62.191.247"
    api_key = os.environ.get("BAHR_API_KEY") or env_map.get("BAHR_API_KEY") or ""
    raw_keys_pool = os.environ.get("GEMINI_API_KEYS") or env_map.get("GEMINI_API_KEYS") or ""
    single_key = os.environ.get("GEMINI_API_KEY") or env_map.get("GEMINI_API_KEY") or ""
    gemini_keys: list[str] = []
    for k in raw_keys_pool.split(","):
        ck = k.strip()
        if ck and ck not in gemini_keys:
            gemini_keys.append(ck)
    if single_key.strip() and single_key.strip() not in gemini_keys:
        gemini_keys.append(single_key.strip())
    tts_voice = os.environ.get("TTS_VOICE") or env_map.get("TTS_VOICE") or "Charon"
    return api_base.rstrip("/"), api_key.strip(), gemini_keys, tts_voice.strip()


API_BASE, API_KEY, GEMINI_API_KEYS, TTS_VOICE = load_initial_config()
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else ""
_GEMINI_KEY_IDX: int = 0
CURRENT_SID: str | None = None
AWS_HEALTH_CACHE: dict[str, Any] = {"ok": False, "ts": 0.0, "detail": "unknown"}

# WebSocket clients: ws -> role ("phone" | "dashboard" | "portal")
WS_CLIENTS: dict[web.WebSocketResponse, str] = {}
LATEST_STATE: dict[str, Any] = {
    "type": "state",
    "stage": "IDLE",
    "message": "برعي يتجول بانتظار سماع بيت من الشعر...",
    "mode": "ready",
    "result": None,
    "timestamp": time.time(),
}
DEMO_TASK: asyncio.Task | None = None
EPISODE_GEN: int = 0
ACTIVE_STAGE_TASK: asyncio.Task | None = None


def interrupt_active_episode() -> int:
    """Cancel any in-flight demo or staged episode broadcast so a new recording starts clean."""
    global EPISODE_GEN, DEMO_TASK, ACTIVE_STAGE_TASK
    EPISODE_GEN += 1
    if DEMO_TASK and not DEMO_TASK.done():
        DEMO_TASK.cancel()
        DEMO_TASK = None
    if ACTIVE_STAGE_TASK and not ACTIVE_STAGE_TASK.done():
        ACTIVE_STAGE_TASK.cancel()
        ACTIVE_STAGE_TASK = None
    return EPISODE_GEN


def presence_counts() -> dict[str, int]:
    phones = sum(1 for r in WS_CLIENTS.values() if r == "phone")
    dashboards = sum(1 for r in WS_CLIENTS.values() if r == "dashboard")
    return {"phones": phones, "dashboards": dashboards, "total": len(WS_CLIENTS)}


async def broadcast(payload: dict[str, Any], remember: bool = True) -> None:
    payload["timestamp"] = time.time()
    payload["presence"] = presence_counts()
    if remember and payload.get("type") in ("state", "stage"):
        LATEST_STATE.update(payload)
    dead: list[web.WebSocketResponse] = []
    text = json.dumps(payload, ensure_ascii=False)
    for ws in list(WS_CLIENTS.keys()):
        try:
            await ws.send_str(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        WS_CLIENTS.pop(ws, None)


def make_ssl_connector() -> TCPConnector:
    # AWS self-signed IP certificates are common on EC2 prototypes; allow cleanly.
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return TCPConnector(ssl=ctx)


async def check_aws_health(force: bool = False) -> dict[str, Any]:
    now = time.time()
    if not force and now - AWS_HEALTH_CACHE["ts"] < 20.0:
        return AWS_HEALTH_CACHE
    try:
        async with ClientSession(connector=make_ssl_connector(), timeout=ClientTimeout(total=6)) as sess:
            async with sess.get(f"{API_BASE}/health") as resp:
                ok = resp.status == 200
                data = await resp.json(content_type=None) if ok else {"status": resp.status}
                AWS_HEALTH_CACHE.update({"ok": ok, "ts": now, "detail": data})
    except Exception as exc:
        AWS_HEALTH_CACHE.update({"ok": False, "ts": now, "detail": str(exc)})
    return AWS_HEALTH_CACHE


def _pick_first(obj: dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
    for k in keys:
        if k in obj and obj[k] not in (None, ""):
            return obj[k]
    return default


def _extract_diac_pairs(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize diverse possible AWS JSON shapes into a uniform UI payload."""
    # Unwrap nested analysis/result objects if present
    nested = {}
    for wrap_key in ("schema", "analysis", "result", "data", "output"):
        val = raw.get(wrap_key)
        if isinstance(val, dict):
            nested.update(val)
    merged = {**nested, **raw}

    # Verse lines
    s1 = _pick_first(merged, ("shatr_1", "first_hemistich", "sadr", "asr_text", "transcript", "raw_text", "text", "input_text"), "")
    s2 = _pick_first(merged, ("shatr_2", "second_hemistich", "ajz"), "")
    if isinstance(s1, list) and s1:
        s1 = str(s1[0])
    if not s1 and isinstance(merged.get("bayt"), str) and merged["bayt"].strip():
        parts = [p.strip() for p in merged["bayt"].splitlines() if p.strip()]
        if parts:
            s1 = parts[0]
            if not s2 and len(parts) > 1:
                s2 = parts[1]
    if not s1 and isinstance(merged.get("verses"), list) and merged["verses"]:
        v0 = merged["verses"][0]
        if isinstance(v0, dict):
            s1 = str(v0.get("shatr_1") or "")
            s2 = str(v0.get("shatr_2") or "")
    raw_verse = f"{s1}\n{s2}".strip() if s2 else str(s1).strip()

    # Strip Arabic diacritics for the pure ASR typewriter view
    no_diac = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", raw_verse)

    rule_text = _pick_first(
        merged,
        ("rule_based", "rule_based_text", "rule_diacritized", "diacritized_rule", "arudi_text"),
        raw_verse,
    )
    ml_text = _pick_first(
        merged,
        ("ml_diacritized", "ml_text", "final_diacritized", "diacritized", "diacritized_text", "tashkeel"),
        raw_verse,
    )
    if isinstance(rule_text, dict):
        rule_text = f"{rule_text.get('shatr_1', '')}\n{rule_text.get('shatr_2', '')}".strip()
    if isinstance(ml_text, dict):
        ml_text = f"{ml_text.get('shatr_1', '')}\n{ml_text.get('shatr_2', '')}".strip()

    tafeelah = _pick_first(merged, ("tafeelah", "tafael", "taf3eela", "feet", "pattern", "prosody_pattern"), "")
    if isinstance(tafeelah, dict):
        s1_feet = [str(x) for x in (tafeelah.get("shatr_1_feet") or [])]
        s2_feet = [str(x) for x in (tafeelah.get("shatr_2_feet") or [])]
        combined = s1_feet + s2_feet
        tafeelah_list = combined if combined else [str(x) for x in (tafeelah.get("feet") or [])]
    elif isinstance(tafeelah, list):
        tafeelah_list = [str(x) for x in tafeelah]
    elif isinstance(tafeelah, str) and tafeelah.strip():
        tafeelah_list = [t.strip() for t in re.split(r"[|،,/\-]+|\s{2,}", tafeelah.strip()) if t.strip()]
    else:
        tafeelah_list = []

    binary_pattern = _pick_first(merged, ("binary_pattern", "bits", "arudi_bits"), "")

    meter_raw = _pick_first(merged, ("meter_ar", "poem_meter", "meter", "meter_name", "bahr"), "")
    if isinstance(meter_raw, int) or (isinstance(meter_raw, str) and meter_raw.isdigit()):
        meter_name = METER_MAP.get(int(meter_raw), str(meter_raw))
    else:
        meter_name = str(meter_raw).strip()

    poet = str(_pick_first(merged, ("poet_name", "poet", "author"), "غير معروف")).strip()
    era = str(_pick_first(merged, ("era", "era_name", "period"), "العصر الكلاسيكي")).strip()
    theme = str(_pick_first(merged, ("theme", "theme_name", "genre"), "عام")).strip()
    is_broken = bool(merged.get("is_broken", False))
    broken_reason = str(_pick_first(merged, ("broken_reason", "reason", "llm_note", "note"), "")).strip()

    reply_text = str(_pick_first(merged, ("reply_ar", "reply_text", "reply", "friendly_reply", "response", "message"), "")).strip()
    if not reply_text:
        if is_broken:
            reply_text = f"انتبه يا صاحبي، البيت فيه كسر في الوزن قريب من بحر {meter_name or 'محدد'}."
        elif meter_name:
            reply_text = f"أهلاً بك يا بني! هذا البيت موزون على بحر {meter_name}" + (f" للشاعر {poet}." if poet and poet != "غير معروف" else ".")
        else:
            reply_text = "سمعت بيتك الجميل يا بني، ودعني أستعرضه معك."

    audio_file = str(_pick_first(merged, ("audio_filename", "audio_file", "tts_file", "audio_path"), "")).strip()
    if audio_file:
        audio_file = Path(audio_file).name
    audio_url_raw = str(_pick_first(merged, ("audio_url", "tts_url"), "")).strip()
    if not audio_file and audio_url_raw:
        audio_file = Path(audio_url_raw.split("?")[0]).name

    return {
        "raw_text": no_diac or raw_verse,
        "rule_based": str(rule_text or raw_verse),
        "ml_diacritized": str(ml_text or raw_verse),
        "tafeelah": tafeelah_list,
        "binary_pattern": str(binary_pattern),
        "meter": meter_name or "غير محدد",
        "poet": poet,
        "era": era,
        "theme": theme,
        "is_broken": is_broken,
        "broken_reason": broken_reason,
        "reply_text": reply_text,
        "audio_filename": audio_file,
        "aws_state": str(raw.get("state") or ""),
        "aws_case": str(raw.get("case") or ""),
        "raw_aws": raw,
    }


async def ensure_aws_session(sess: ClientSession) -> str:
    global CURRENT_SID
    if CURRENT_SID:
        return CURRENT_SID
    headers = {"X-API-Key": API_KEY, "Content-Type": "application/json"}
    async with sess.post(
        f"{API_BASE}/session",
        headers=headers,
        json={"generate_tts": False, "use_llm": True},
    ) as resp:
        text = await resp.text()
        if resp.status != 200:
            raise RuntimeError(f"AWS /session failed ({resp.status}): {text[:240]}")
        data = json.loads(text)
        sid = data.get("session_id") or data.get("sid") or data.get("id")
        if not sid:
            raise RuntimeError(f"AWS /session returned no sid: {data}")
        CURRENT_SID = str(sid)
        return CURRENT_SID


async def stream_staged_result(
    normalized: dict[str, Any],
    audio_url: str | None,
    mode: str,
    fast: bool = False,
    gen: int | None = None,
) -> None:
    d_step = 0.05 if fast else 2.2
    d_lib = 0.05 if fast else 2.8

    try:
        if gen is not None and gen != EPISODE_GEN:
            return
        await broadcast({
            "type": "stage",
            "stage": "STEP_ASR",
            "mode": mode,
            "message": "تُدوَّن الأبيات حرفاً حرفاً على المخطوطة...",
            "result": normalized,
        })
        await asyncio.sleep(d_step)

        if gen is not None and gen != EPISODE_GEN:
            return
        await broadcast({
            "type": "stage",
            "stage": "STEP_RULE_BASED",
            "mode": mode,
            "message": "يجري الآن التشكيل الأولي بالقواعد العروضية (Rule-Based)...",
            "result": normalized,
        })
        await asyncio.sleep(d_step)

        if gen is not None and gen != EPISODE_GEN:
            return
        await broadcast({
            "type": "stage",
            "stage": "STEP_ML",
            "mode": mode,
            "message": "نموذج التعلم الآلي يراجع التشكيل ويستخرج التفعيلات...",
            "result": normalized,
        })
        await asyncio.sleep(d_step)

        if gen is not None and gen != EPISODE_GEN:
            return
        await broadcast({
            "type": "stage",
            "stage": "STEP_LIBRARY",
            "mode": mode,
            "message": f"يبحث برعي في مكتبة البحور عن «{normalized['meter']}»...",
            "result": normalized,
        })
        await asyncio.sleep(d_lib)

        if gen is not None and gen != EPISODE_GEN:
            return
        await broadcast({
            "type": "stage",
            "stage": "SPEAKING",
            "mode": mode,
            "message": normalized["reply_text"],
            "audio_url": audio_url,
            "result": normalized,
        })
    except asyncio.CancelledError:
        return


DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "tawil": {
        "raw_text": "قفا نبك من ذكرى حبيب ومنزل\nبسقط اللوى بين الدخول فحومل",
        "rule_based": "قِفا نَبكِ مِن ذِكرى حَبيبٍ وَمَنزِلِ\nبِسِقطِ اللِوى بَينَ الدَخولِ فَحَومَلِ",
        "ml_diacritized": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ\nبِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        "tafeelah": ["فَعُولُنْ", "مَفَاعِيلُنْ", "فَعُولُنْ", "مَفَاعِلُنْ", "فَعُولُنْ", "مَفَاعِيلُنْ", "فَعُولُنْ", "مَفَاعِلُنْ"],
        "binary_pattern": "10101 1010101 10101 101101",
        "meter": "الطويل",
        "poet": "امرؤ القيس",
        "era": "العصر الجاهلي",
        "theme": "قصيدة المعلقات",
        "is_broken": False,
        "broken_reason": "",
        "reply_text": "أهلاً بك يا بني! هذا البيت موزونٌ ومضبوطٌ على البحر الطويل، وهو من معلقة امرئ القيس في العصر الجاهلي. اسمعه معي!",
        "audio_url": "/demo-audio/verse.wav",
    },
    "kamel": {
        "raw_text": "هل غادر الشعراء من متردم\nأم هل عرفت الدار بعد توهم",
        "rule_based": "هَل غادَرَ الشُعَراءُ مِن مُتَرَدِّمِ\nأَم هَل عَرَفتَ الدارَ بَعدَ تَوَهُّمِ",
        "ml_diacritized": "هَلْ غَادَرَ الشُّعَرَاءُ مِنْ مُتَرَدِّمِ\nأَمْ هَلْ عَرَفْتَ الدَّارَ بَعْدَ تَوَهُّمِ",
        "tafeelah": ["مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ", "مُتَفَاعِلُنْ"],
        "binary_pattern": "1011101 1010101 1011101",
        "meter": "الكامل",
        "poet": "عنترة بن شداد",
        "era": "العصر الجاهلي",
        "theme": "قصيدة المعلقات",
        "is_broken": False,
        "broken_reason": "",
        "reply_text": "يا سلام على الفصاحة! بيتٌ تامُّ الوزن على بحر الكامل للشاعر الفارس عنترة بن شداد.",
        "audio_url": "/demo-audio/verse.wav",
    },
    "broken": {
        "raw_text": "إن الثمانين وبلغتها حقا\nقد أحوجت سمعي إلى ترجمان",
        "rule_based": "إِنَّ الثَمانينَ وَبُلِّغتَها حَقّاً\nقَد أَحوَجَت سَمعي إِلى تُرجُمانِ",
        "ml_diacritized": "إِنَّ الثَّمَانِينَ وَبُلِّغْتَهَا حَقًّا\nقَدْ أَحْوَجَتْ سَمْعِي إِلَى تُرْجُمَانْ",
        "tafeelah": ["مُسْتَفْعِلُنْ", "مُسْتَفْعِلُنْ", "فَاعِلُنْ", "⚠ زيادة تفعيلة"],
        "binary_pattern": "1010101 1010101 101101 101!",
        "meter": "البسيط",
        "poet": "عوف بن محلم (مُعدّل)",
        "era": "العصر العباسي",
        "theme": "اختبار كسر الوزن",
        "is_broken": True,
        "broken_reason": "كلمة «حقاً» زائدة في آخر الشطر الأول فكُسِرت تفعيلة العروض.",
        "reply_text": "انتبه يا بني! البيت فيه كسرٌ في الوزن رغم أنه قريبٌ من بحر البسيط؛ كلمة «حقاً» في الشطر الأول زائدة على التفعيلة.",
        "audio_url": None,
    },
}


# ========================== ROUTE HANDLERS ==========================
async def handle_page(filename: str) -> web.Response:
    path = STATIC_DIR / filename
    if not path.exists():
        return web.Response(status=404, text=f"Missing {filename}")
    return web.FileResponse(path, headers={"Cache-Control": "no-store"})


async def route_index(_: web.Request) -> web.Response:
    return await handle_page("index.html")


async def route_phone(_: web.Request) -> web.Response:
    return await handle_page("phone.html")


async def route_dashboard(_: web.Request) -> web.Response:
    return await handle_page("dashboard.html")


async def route_demo_audio(request: web.Request) -> web.Response:
    name = Path(request.match_info["name"]).name
    fp = DEMO_AUDIO_DIR / name
    if not fp.exists() or fp.suffix.lower() not in (".wav", ".mp3"):
        return web.Response(status=404, text="Audio not found")
    return web.FileResponse(fp)


async def route_local_audio(request: web.Request) -> web.Response:
    name = Path(request.match_info["filename"]).name
    fp = LOCAL_TTS_DIR / name
    if not fp.exists() or fp.suffix.lower() != ".wav":
        return web.Response(status=404, text="Local TTS audio not found")
    return web.FileResponse(fp, headers={"Content-Type": "audio/wav", "Cache-Control": "public, max-age=86400"})


def _extract_pcm_from_bytes(audio_bytes: bytes) -> tuple[bytes, int]:
    if audio_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            return wf.readframes(wf.getnframes()), wf.getframerate()
    return audio_bytes, 24000


async def _gemini_interactions_tts(
    sess: ClientSession, text: str, style: str, voice: str = "Charon"
) -> tuple[bytes, int]:
    last_err: str = "No TTS models attempted"
    payload = {
        "input": [{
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
        "response_format": {"type": "audio"},
        "generation_config": {
            "speech_config": [{"voice": voice}],
        },
    }
    global _GEMINI_KEY_IDX
    if not GEMINI_API_KEYS:
        raise RuntimeError("No Gemini API keys configured")

    n_keys = len(GEMINI_API_KEYS)
    start_idx = _GEMINI_KEY_IDX % n_keys
    for offset in range(n_keys):
        idx = (start_idx + offset) % n_keys
        cur_key = GEMINI_API_KEYS[idx]
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": cur_key,
        }
        for model in BURAI_TTS_MODELS:
            body = {"model": model, **payload}
            try:
                async with sess.post(
                    "https://generativelanguage.googleapis.com/v1beta/interactions",
                    headers=headers,
                    json=body,
                    timeout=ClientTimeout(total=45),
                ) as resp:
                    if resp.status in (429, 401, 403, 500, 503):
                        last_err = f"key#{idx + 1} {model} HTTP {resp.status}"
                        print(f"[Local TTS] {last_err}, switching...", flush=True)
                        continue
                    if resp.status != 200:
                        err_txt = await resp.text()
                        last_err = f"key#{idx + 1} {model} HTTP {resp.status}: {err_txt[:140]}"
                        print(f"[Local TTS] {last_err}, switching...", flush=True)
                        continue
                    data = await resp.json()
                    b64_audio = ""
                    for step in data.get("steps") or []:
                        for item in step.get("content") or []:
                            if isinstance(item, dict) and item.get("data"):
                                b64_audio = str(item["data"])
                                break
                        if b64_audio:
                            break
                    if not b64_audio:
                        for out in data.get("outputs") or []:
                            if isinstance(out, dict) and out.get("data"):
                                b64_audio = str(out["data"])
                                break
                    if not b64_audio:
                        last_err = f"key#{idx + 1} {model} returned no audio data"
                        continue
                    _GEMINI_KEY_IDX = idx
                    print(f"[Local TTS] OK via key#{idx + 1} {model} ({voice})", flush=True)
                    return _extract_pcm_from_bytes(base64.b64decode(b64_audio))
            except asyncio.TimeoutError:
                last_err = f"key#{idx + 1} {model} timed out"
                print(f"[Local TTS] {last_err}, switching...", flush=True)
                continue

    raise RuntimeError(f"Local Burai 3.8 TTS failed across all {n_keys} keys: {last_err}")


BURAI_EPISODE_OUTRO_TTS = "هَا، عِنْدَك أَبْيَات تَانِي حَابِّب نِشُوفْهَا سَوَا؟ قُولِّي."
_OUTRO_SPLIT_RE = re.compile(
    r"((?:ه[\u064B-\u065F\u0670]*ا)[،,\s]+(?:ع[\u064B-\u065F\u0670]*ن[\u064B-\u065F\u0670]*د[\u064B-\u065F\u0670]*ك).*)$"
)


def _split_reply_and_outro(reply_text: str) -> tuple[str, str]:
    text = str(reply_text or "").strip()
    if not text:
        return "", ""
    m = _OUTRO_SPLIT_RE.search(text)
    if m and m.start() > 0:
        main_part = text[: m.start()].strip()
        outro_part = m.group(1).strip()
        if main_part:
            return main_part, outro_part
    if text.endswith(BURAI_EPISODE_OUTRO_TTS) and len(text) > len(BURAI_EPISODE_OUTRO_TTS):
        return text[: -len(BURAI_EPISODE_OUTRO_TTS)].strip(), BURAI_EPISODE_OUTRO_TTS
    return text, ""


async def synthesize_burai_tts_local(normalized: dict[str, Any]) -> str | None:
    if not GEMINI_API_KEY:
        return None
    reply_text = str(normalized.get("reply_text") or "").strip()
    verse_text = str(normalized.get("ml_diacritized") or "").strip()
    if not reply_text:
        return None
    should_recite = (
        bool(verse_text)
        and not bool(normalized.get("is_broken", False))
        and normalized.get("aws_state") != "awaiting_dataset_confirmation"
    )
    if should_recite:
        main_reply, outro_text = _split_reply_and_outro(reply_text)
    else:
        main_reply, outro_text = reply_text, ""

    key = hashlib.md5(
        f"v2_order|{BURAI_REPLY_STYLE}|{BURAI_POEM_STYLE}|{main_reply}|{verse_text}|{outro_text}|{should_recite}|{TTS_VOICE}|wav".encode("utf-8")
    ).hexdigest()[:12]
    LOCAL_TTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = LOCAL_TTS_DIR / f"burai_{key}.wav"
    if out_file.exists() and out_file.stat().st_size > 1000:
        return f"/api/local-audio/{out_file.name}"

    async with ClientSession(timeout=ClientTimeout(total=120)) as sess:
        reply_pcm, rate = await _gemini_interactions_tts(sess, main_reply, BURAI_REPLY_STYLE, TTS_VOICE)
        chunks = [reply_pcm]
        if should_recite:
            verse_pcm, v_rate = await _gemini_interactions_tts(sess, verse_text, BURAI_POEM_STYLE, TTS_VOICE)
            if v_rate == rate:
                chunks.append(b"\x00" * int(rate * 2 * 0.8))
                chunks.append(verse_pcm)
            if outro_text:
                outro_hash = hashlib.md5(f"{BURAI_REPLY_STYLE}|{outro_text}|{TTS_VOICE}".encode("utf-8")).hexdigest()[:12]
                outro_file = LOCAL_TTS_DIR / f"outro_{outro_hash}.wav"
                if outro_file.exists() and outro_file.stat().st_size > 1000:
                    outro_pcm, o_rate = _extract_pcm_from_bytes(outro_file.read_bytes())
                else:
                    outro_pcm, o_rate = await _gemini_interactions_tts(sess, outro_text, BURAI_REPLY_STYLE, TTS_VOICE)
                    with wave.open(str(outro_file), "wb") as owf:
                        owf.setnchannels(1)
                        owf.setsampwidth(2)
                        owf.setframerate(o_rate)
                        owf.writeframes(outro_pcm)
                if o_rate == rate:
                    chunks.append(b"\x00" * int(rate * 2 * 0.7))
                    chunks.append(outro_pcm)
        chunks.append(b"\x00" * int(rate * 2 * 0.4))

    with wave.open(str(out_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(chunks))

    return f"/api/local-audio/{out_file.name}"


async def route_ws(request: web.Request) -> web.WebSocketResponse:
    role = request.query.get("role", "portal")
    if role not in ("phone", "dashboard", "portal"):
        role = "portal"
    ws = web.WebSocketResponse(heartbeat=25)
    await ws.prepare(request)
    WS_CLIENTS[ws] = role

    # Send snapshot immediately
    await ws.send_str(json.dumps({**LATEST_STATE, "presence": presence_counts()}, ensure_ascii=False))
    await broadcast({"type": "presence"}, remember=False)

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    if data.get("type") == "ping":
                        await ws.send_str(json.dumps({"type": "pong"}))
                    elif data.get("type") == "state":
                        stage = str(data.get("stage", "IDLE"))
                        if stage == "LISTENING":
                            interrupt_active_episode()
                        elif stage == "IDLE" and LATEST_STATE.get("stage") == "LISTENING":
                            continue
                        await broadcast({
                            "type": "state",
                            "stage": stage,
                            "message": data.get("message", ""),
                            "level": data.get("level", 0),
                        })
                    elif data.get("type") == "remote_cmd":
                        if data.get("cmd") == "start_rec":
                            interrupt_active_episode()
                        await broadcast({
                            "type": "remote_cmd",
                            "cmd": data.get("cmd"),
                            "payload": data.get("payload"),
                        }, remember=False)
                except Exception:
                    pass
    finally:
        WS_CLIENTS.pop(ws, None)
        await broadcast({"type": "presence"}, remember=False)
    return ws


async def route_get_config(_: web.Request) -> web.Response:
    health = await check_aws_health(force=False)
    return web.json_response({
        "api_base": API_BASE,
        "has_key": bool(API_KEY),
        "aws_healthy": bool(health.get("ok")),
        "aws_detail": health.get("detail"),
        "presence": presence_counts(),
    })


async def route_post_config(request: web.Request) -> web.Response:
    global API_BASE, API_KEY, CURRENT_SID
    body = await request.json()
    new_base = str(body.get("api_base") or "").strip().rstrip("/")
    new_key = body.get("api_key")
    if new_base:
        API_BASE = new_base
        CURRENT_SID = None
    if new_key is not None:
        API_KEY = str(new_key).strip()
        CURRENT_SID = None
    health = await check_aws_health(force=True)
    return web.json_response({
        "ok": True,
        "api_base": API_BASE,
        "has_key": bool(API_KEY),
        "aws_healthy": bool(health.get("ok")),
    })


async def route_state(request: web.Request) -> web.Response:
    body = await request.json()
    stage = str(body.get("stage", "IDLE"))
    message = str(body.get("message", ""))
    if stage == "LISTENING":
        interrupt_active_episode()
    await broadcast({"type": "state", "stage": stage, "message": message})
    return web.json_response({"ok": True, "stage": stage})


async def route_proxy_audio(request: web.Request) -> web.Response:
    sid = request.match_info["sid"]
    filename = Path(request.match_info["filename"]).name
    if not API_KEY:
        return web.Response(status=401, text="Missing API key")
    async with ClientSession(connector=make_ssl_connector(), timeout=ClientTimeout(total=30)) as sess:
        async with sess.get(f"{API_BASE}/audio/{sid}/{filename}", headers={"X-API-Key": API_KEY}) as resp:
            if resp.status != 200:
                return web.Response(status=resp.status, text=await resp.text())
            data = await resp.read()
            ctype = resp.headers.get("Content-Type", "audio/wav")
            return web.Response(body=data, content_type=ctype)


async def _run_aws_analysis(endpoint_kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    global CURRENT_SID, ACTIVE_STAGE_TASK
    my_gen = interrupt_active_episode()
    await broadcast({
        "type": "stage",
        "stage": "PROCESSING",
        "mode": "aws",
        "message": "يرتشف برعي فنجان قهوته ريثما تُحَلَّل الأبيات على السحابة...",
        "result": None,
    })

    if not API_KEY:
        msg = "مفتاح X-API-Key الخاص بسيرفر AWS غير مضاف بعد — يمكنك استخدام زر «تجربة محاكاة» أو إضافة المفتاح من الإعدادات."
        await broadcast({"type": "state", "stage": "IDLE", "message": msg})
        return {"ok": False, "needs_key": True, "message": msg}

    async def _post_aws(sess: ClientSession, sid: str, body: dict[str, Any]) -> tuple[int, str]:
        if endpoint_kind == "audio":
            path = f"/analyze-audio/{sid}"
        elif endpoint_kind == "reply":
            path = f"/reply/{sid}"
        else:
            path = f"/analyze/{sid}"
        headers = {"X-API-Key": API_KEY, "Content-Type": "application/json"}
        async with sess.post(f"{API_BASE}{path}", headers=headers, json=body) as resp:
            return resp.status, await resp.text()

    try:
        async with ClientSession(connector=make_ssl_connector(), timeout=ClientTimeout(total=120)) as sess:
            sid = await ensure_aws_session(sess)
            req_body = dict(payload)
            status, raw_text = await _post_aws(sess, sid, req_body)
            if status == 404:
                # Session expired, recreate once
                CURRENT_SID = None
                sid = await ensure_aws_session(sess)
                status, raw_text = await _post_aws(sess, sid, req_body)
            if status == 500 and req_body.get("generate_tts"):
                # Remote TTS worker on AWS returned 500 — retry cleanly without server TTS
                print(f"[AWS fallback] {endpoint_kind} returned 500 with generate_tts=True; retrying with generate_tts=False")
                req_body["generate_tts"] = False
                status, raw_text = await _post_aws(sess, sid, req_body)
            if status != 200:
                raise RuntimeError(f"AWS {status}: {raw_text[:280]}")
            raw_json = json.loads(raw_text)

        if my_gen != EPISODE_GEN:
            return {"ok": False, "cancelled": True, "message": "تم إلغاء الطلب السابق لبدء تسجيل جديد."}

        normalized = _extract_diac_pairs(raw_json if isinstance(raw_json, dict) else {"text": str(raw_json)})
        audio_url = f"/api/audio/{sid}/{normalized['audio_filename']}" if normalized["audio_filename"] else None
        if not audio_url and payload.get("generate_tts", True) and GEMINI_API_KEY:
            try:
                audio_url = await synthesize_burai_tts_local(normalized)
            except Exception as tts_exc:
                print(f"[Local TTS] fallback failed: {tts_exc}", flush=True)
                audio_url = None
            if my_gen != EPISODE_GEN:
                return {"ok": False, "cancelled": True, "message": "تم إلغاء الطلب السابق لبدء تسجيل جديد."}
        print(
            f"[API] {endpoint_kind} -> case={normalized.get('aws_case')} "
            f"state={normalized.get('aws_state')} meter={normalized.get('meter')} "
            f"poet={normalized.get('poet')} audio={audio_url}",
            flush=True,
        )
        if endpoint_kind == "reply" and (not normalized["raw_text"] or normalized.get("aws_case") == "case_1_dataset_confirmed"):
            prev = LATEST_STATE.get("result")
            if isinstance(prev, dict):
                merged_res = dict(prev)
                for key in ("raw_text", "rule_based", "ml_diacritized", "tafeelah", "binary_pattern", "meter", "poet", "era", "theme", "is_broken", "broken_reason"):
                    val = normalized.get(key)
                    if val not in ("", [], None) and not (key == "meter" and val == "غير محدد") and not (key == "poet" and val == "غير معروف"):
                        merged_res[key] = val
                merged_res["reply_text"] = normalized["reply_text"]
                merged_res["audio_filename"] = normalized["audio_filename"]
                merged_res["aws_state"] = normalized["aws_state"]
                merged_res["aws_case"] = normalized["aws_case"]
                merged_res["raw_aws"] = normalized["raw_aws"]
                normalized = merged_res
            await broadcast({
                "type": "stage",
                "stage": "SPEAKING",
                "mode": "aws",
                "message": normalized["reply_text"],
                "audio_url": audio_url,
                "result": normalized,
            })
        else:
            ACTIVE_STAGE_TASK = asyncio.create_task(stream_staged_result(normalized, audio_url, mode="aws", gen=my_gen))
        return {"ok": True, "sid": sid, "result": normalized, "audio_url": audio_url}
    except Exception as exc:
        if my_gen != EPISODE_GEN:
            return {"ok": False, "cancelled": True}
        err_msg = f"تعذر الاتصال بسيرفر AWS: {exc}"
        await broadcast({"type": "state", "stage": "IDLE", "message": err_msg})
        return {"ok": False, "error": str(exc), "message": err_msg}


async def route_analyze_audio(request: web.Request) -> web.Response:
    body = await request.json()
    audio_b64 = str(body.get("audio_base64") or "").strip()
    if not audio_b64:
        return web.json_response({"ok": False, "message": "Missing audio_base64"}, status=400)
    res = await _run_aws_analysis("audio", {"audio_base64": audio_b64, "generate_tts": bool(body.get("generate_tts", True))})
    return web.json_response(res, status=200 if res.get("ok") or res.get("needs_key") else 502)


async def route_analyze_text(request: web.Request) -> web.Response:
    body = await request.json()
    s1 = str(body.get("shatr_1") or "").strip()
    s2 = str(body.get("shatr_2") or "").strip()
    if not s1:
        return web.json_response({"ok": False, "message": "Missing shatr_1"}, status=400)
    res = await _run_aws_analysis("text", {"shatr_1": s1, "shatr_2": s2, "generate_tts": bool(body.get("generate_tts", True))})
    return web.json_response(res, status=200 if res.get("ok") or res.get("needs_key") else 502)


async def transcribe_confirm_audio_gemini(audio_b64: str) -> str:
    if not GEMINI_API_KEYS:
        return ""
    prompt = (
        "استمع للتسجيل الصوتي بالعربية المصرية. "
        "إذا كان المتحدث يوافق (آه / أيوة / نعم / صح / تمام / هو ده) أجب بكلمة واحدة فقط: آه. "
        "إذا كان يرفض (لأ / لا / مش ده / غلط / بيت تاني) أجب بكلمة واحدة فقط: لأ. "
        "إذا كان يلقي بيت شعر جديد مختلف اكتب نص البيت فقط بدون أي شرح."
    )
    body = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": "audio/wav", "data": audio_b64}},
            ],
        }],
    }
    txt = ""
    n_keys = len(GEMINI_API_KEYS)
    start_idx = _GEMINI_KEY_IDX % n_keys
    try:
        async with ClientSession(timeout=ClientTimeout(total=30)) as sess:
            for offset in range(n_keys):
                idx = (start_idx + offset) % n_keys
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": GEMINI_API_KEYS[idx],
                }
                async with sess.post(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                    headers=headers,
                    json=body,
                ) as resp:
                    if resp.status in (429, 401, 403):
                        print(f"[Confirm STT] key#{idx + 1} HTTP {resp.status}, switching...", flush=True)
                        continue
                    if resp.status != 200:
                        return ""
                    data = await resp.json()
                    parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
                    txt = " ".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
                    break
    except Exception as exc:
        print(f"[Confirm STT] Gemini error: {exc}", flush=True)
        return ""
    if not txt:
        return ""

    norm = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", txt.lower())
    norm = re.sub(r"[إأآ]", "ا", norm).replace("ى", "ي").replace("ة", "ه")
    norm = " ".join(re.sub(r"[^\u0621-\u064Aa-z0-9\s]", " ", norm).split())
    if re.search(r"(^|\s)(لا|لأ|لاء|لاه|مش|غلط|تاني|اخر|غيره|no|nope)(\s|$)", norm):
        return "لأ"
    if re.search(r"(^|\s)(اه|آه|ايوه|ايوا|نعم|صح|تمام|مظبوط|مضبوط|موافق|ماشي|هو|ده|دا|yes|ok)(\s|$)", norm):
        return "آه"
    return txt


async def route_reply(request: web.Request) -> web.Response:
    body = await request.json()
    user_input = body.get("user_input")
    if isinstance(user_input, list):
        cleaned = [str(x).strip() for x in user_input if str(x).strip()]
        if not cleaned:
            return web.json_response({"ok": False, "message": "Missing user_input"}, status=400)
        payload_input: Any = cleaned
    else:
        text_input = str(user_input or "").strip()
        if not text_input:
            return web.json_response({"ok": False, "message": "Missing user_input"}, status=400)
        payload_input = text_input
    res = await _run_aws_analysis("reply", {"user_input": payload_input, "generate_tts": bool(body.get("generate_tts", True))})
    return web.json_response(res, status=200 if res.get("ok") or res.get("needs_key") else 502)


async def route_reply_audio(request: web.Request) -> web.Response:
    body = await request.json()
    audio_b64 = str(body.get("audio_base64") or "").strip()
    if not audio_b64:
        return web.json_response({"ok": False, "message": "Missing audio_base64"}, status=400)
    gen_tts = bool(body.get("generate_tts", True))
    ans = await transcribe_confirm_audio_gemini(audio_b64)
    print(f"[Confirm STT] classified as: {ans!r}", flush=True)
    if ans in ("آه", "لأ"):
        res = await _run_aws_analysis("reply", {"user_input": ans, "generate_tts": gen_tts})
    else:
        res = await _run_aws_analysis("audio", {"audio_base64": audio_b64, "generate_tts": gen_tts})
    return web.json_response(res, status=200 if res.get("ok") or res.get("needs_key") else 502)


async def _run_demo_sequence(preset_key: str, fast: bool = False, gen: int | None = None) -> None:
    preset = DEMO_PRESETS.get(preset_key, DEMO_PRESETS["tawil"])
    try:
        if gen is not None and gen != EPISODE_GEN:
            return
        await broadcast({
            "type": "stage",
            "stage": "LISTENING",
            "mode": "demo",
            "message": "برعي ينصت إليك الآن بكل انتباه...",
            "result": None,
        })
        await asyncio.sleep(0.05 if fast else 2.2)

        if gen is not None and gen != EPISODE_GEN:
            return
        await broadcast({
            "type": "stage",
            "stage": "PROCESSING",
            "mode": "demo",
            "message": "يرتشف برعي قهوته العربية بينما يُستمع للتسجيل...",
            "result": None,
        })
        await asyncio.sleep(0.05 if fast else 2.2)

        await stream_staged_result(preset, preset.get("audio_url"), mode="demo", fast=fast, gen=gen)
    except asyncio.CancelledError:
        return


async def route_demo(request: web.Request) -> web.Response:
    global DEMO_TASK
    try:
        body = await request.json()
    except Exception:
        body = {}
    preset_key = str(body.get("preset") or "tawil")
    fast = bool(body.get("fast", False))
    if preset_key not in DEMO_PRESETS:
        preset_key = "tawil"
    my_gen = interrupt_active_episode()
    if fast:
        await _run_demo_sequence(preset_key, fast=True, gen=my_gen)
    else:
        DEMO_TASK = asyncio.create_task(_run_demo_sequence(preset_key, fast=False, gen=my_gen))
    return web.json_response({"ok": True, "started": True, "preset": preset_key, "episode": DEMO_PRESETS[preset_key]})


async def install_loop_exception_handler(_: web.Application) -> None:
    loop = asyncio.get_running_loop()

    def _handler(lp: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        lp.default_exception_handler(context)

    loop.set_exception_handler(_handler)


async def add_sprite_cache_headers(request: web.Request, response: web.StreamResponse) -> None:
    if request.path.startswith("/static/sprites/"):
        response.headers["Cache-Control"] = "public, max-age=86400"


def create_app() -> web.Application:
    app = web.Application(client_max_size=30 * 1024 * 1024)
    app.on_startup.append(install_loop_exception_handler)
    app.on_response_prepare.append(add_sprite_cache_headers)
    app.router.add_get("/", route_index)
    app.router.add_get("/phone", route_phone)
    app.router.add_get("/dashboard", route_dashboard)
    app.router.add_get("/ws", route_ws)
    app.router.add_get("/demo-audio/{name}", route_demo_audio)
    app.router.add_get("/api/local-audio/{filename}", route_local_audio)
    app.router.add_get("/api/config", route_get_config)
    app.router.add_post("/api/config", route_post_config)
    app.router.add_post("/api/state", route_state)
    app.router.add_post("/api/analyze-audio", route_analyze_audio)
    app.router.add_post("/api/analyze-text", route_analyze_text)
    app.router.add_post("/api/reply", route_reply)
    app.router.add_post("/api/reply-audio", route_reply_audio)
    app.router.add_get("/api/audio/{sid}/{filename}", route_proxy_audio)
    app.router.add_post("/api/demo", route_demo)
    app.router.add_static("/static", STATIC_DIR, show_index=False)
    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"Wazn Al-Buhur (وزن البحور) WebApp running on http://localhost:{port}")
    print(f"  Launcher  : http://localhost:{port}/")
    print(f"  Dashboard : http://localhost:{port}/dashboard")
    print(f"  Phone     : http://localhost:{port}/phone")
    print(f"  AWS Base  : {API_BASE} | Key loaded: {bool(API_KEY)} | Local Burai TTS ({TTS_VOICE}): {len(GEMINI_API_KEYS)} keys")
    web.run_app(create_app(), host=["0.0.0.0", "::"], port=port)
