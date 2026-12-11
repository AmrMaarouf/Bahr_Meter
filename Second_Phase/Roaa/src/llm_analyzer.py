"""
Arabic LLM explanation & prosodic repair stage for Bahr_Meter lookup results.

Consumes the structured output of `analyze_bayt` / `analyze_bayts` and produces:
1. Natural Arabic analysis for valid verses (meter, poet, era, theme, tafeelahs).
2. Single-tafeelah break diagnosis: closest meter, exact broken Arabic word,
   required tafeelah, and context-fitting replacement words on that weight.
3. Explicit rejection when a bayt/poem is broken in >1 tafeelah or >1 bayt
   ("مش تابع لأي بحر من البحور الستة عشر").
4. A `tts_schema` dict directly compatible with `Second_Phase/TTS/src/tts_engine.py`.
"""

import json
import os
from pathlib import Path
from typing import Any, Optional

DEFAULT_LLM_MODELS: tuple[str, ...] = ("gemini-2.5-flash", "gemini-2.5-flash-lite")

SYSTEM_INSTRUCTION = """أنت خبير عروض وشعر عربي تشرح نتائج تحليل الأبيات باللغة العربية الواضحة والمباشرة.
التزم التزاماً صارماً بالحقائق المرجعية الواردة في JSON المدخل ولا تخترع اسم شاعر أو عصر أو بحر غير موجود في البيانات:
1. إذا كانت الحالة `found_in_dataset` أو `exact`:
   - وضّح أن البيت سليم وموزون، واذكر اسم البحر (وكونه تاماً أم مجزوءاً/مخلعاً...) وتفعيلاته.
   - إذا توفرت معلومات الشاعر والعصر والغرض في البيانات فاذكرها بوضوح (ولا تخترعها إذا كانت "غير معروف").
   - إذا كان `need_another_bayt=true` فأخبر المستخدم بالبحور المحتملة واطلب بيتاً ثانياً للحسم.
2. إذا كانت الحالة `near_miss` (كسر في تفعيلة واحدة فقط):
   - اذكر اسم أقرب بحر (`closest_meter`).
   - حدّد الكلمة نفسها في البيت بالعربي التي وقع فيها الكسر (`broken_word`)؛ وإذا كانت `broken_words` فارغة فاستنتج الكلمة المقابلة لموضع التفعيلة المكسورة (`broken_foot_index`) من نص الشطر بدقة.
   - وضّح كيف يجب أن تكون التفعيلة الصحيحة (`expected_foot` ووزنها).
   - اقترح من 3 إلى 5 كلمات عربية فصيحة تناسب معنى البيت وتنضبط على وزن التفعيلة المطلوبة تماماً (`suggested_words`).
3. إذا كانت الحالة `broken` (`belongs_to_meter=false`، سواء بسبب كسر في أكثر من تفعيلة أو في أكثر من بيت أو عدم تطابق الأشطر/الأبيات):
   - اذكر صراحة أن البيت (أو الأبيات) مكسور في أكثر من تفعيلة أو لا يتبع أي بحر من البحور العربية الستة عشر، ولا تنسبه لأي بحر.
أجب بصيغة JSON فقط بالمفاتيح المطلوبة."""


def _load_api_key() -> str:
    """Resolve GEMINI_API_KEY (or GOOGLE_API_KEY) from environment or .env without logging it."""
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        key = os.environ.get(var_name, "").strip()
        if key:
            return key

    for base in (
        Path.cwd(),
        Path(__file__).resolve().parents[1],
        Path(__file__).resolve().parents[2],
        Path(__file__).resolve().parents[3],
    ):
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


def create_llm_client(api_key: Optional[str] = None, timeout_ms: int = 60_000):
    """Create a `google.genai.Client` configured for Gemini text generation."""
    from google import genai

    return genai.Client(
        api_key=api_key or _load_api_key(),
        http_options={
            "api_version": "v1beta",
            "timeout": timeout_ms,
            "retry_options": {"attempts": 1},
        },
    )


def _compact_analysis_for_prompt(analysis: dict[str, Any]) -> dict[str, Any]:
    """Keep only the facts the LLM needs so prompts stay concise and grounded."""
    payload = {
        "status": analysis.get("status"),
        "belongs_to_meter": analysis.get("belongs_to_meter"),
        "is_broken": analysis.get("is_broken"),
        "shatr_1": analysis.get("asr_shatr_1", analysis.get("shatr_1", "")),
        "shatr_2": analysis.get("asr_shatr_2", analysis.get("shatr_2", "")),
        "need_another_bayt": analysis.get("need_another_bayt", False),
        "break_scope": analysis.get("break_scope"),
        "broken_reason": analysis.get("broken_reason"),
        "notes": analysis.get("notes", []),
    }
    if analysis.get("match"):
        payload["match"] = analysis["match"]
        payload["match_type"] = analysis.get("match_type")
    if analysis.get("meters"):
        payload["meters"] = analysis["meters"]
    if analysis.get("broken_details"):
        payload["broken_details"] = analysis["broken_details"]
    if analysis.get("bayts"):
        payload["bayts_summary"] = [
            {
                "shatr_1": b.get("asr_shatr_1", ""),
                "shatr_2": b.get("asr_shatr_2", ""),
                "status": b.get("status"),
                "meter_ids": b.get("meter_ids", []),
                "break_scope": b.get("break_scope"),
                "broken_reason": b.get("broken_reason"),
            }
            for b in analysis["bayts"]
        ]
    return payload


def build_tts_schema(analysis: dict[str, Any], llm_result: dict[str, Any]) -> dict[str, Any]:
    """Build a schema dict compatible with `Second_Phase/TTS/src/tts_engine.py`."""
    status = analysis.get("status")
    shatr_1 = analysis.get("asr_shatr_1", analysis.get("shatr_1", ""))
    shatr_2 = analysis.get("asr_shatr_2", analysis.get("shatr_2", ""))

    if status == "found_in_dataset" and analysis.get("match"):
        m = analysis["match"]
        return {
            "is_broken": False,
            "poet_name": m.get("poet") or "غير معروف",
            "poem_meter": m.get("meter_id") or m.get("meter_ar"),
            "era_id": m.get("era_id", 0),
            "theme_id": m.get("theme_id", 0),
            "shatr_1": m.get("shatr_1") or shatr_1,
            "shatr_2": m.get("shatr_2") or shatr_2,
            "llm_note": llm_result.get("reply_ar", ""),
        }

    if status == "exact":
        meters = analysis.get("meters") or []
        mid = meters[0]["meter_id"] if len(meters) == 1 else (meters[0]["meter_ar"] if meters else None)
        return {
            "is_broken": False,
            "poet_name": "غير معروف",
            "poem_meter": mid,
            "era_id": 0,
            "theme_id": 0,
            "shatr_1": shatr_1,
            "shatr_2": shatr_2,
            "llm_note": llm_result.get("reply_ar", ""),
        }

    if status == "near_miss":
        meters = analysis.get("meters") or []
        mid = meters[0]["meter_id"] if meters else None
        return {
            "is_broken": True,
            "poet_name": "غير معروف",
            "poem_meter": mid,
            "era_id": 0,
            "theme_id": 0,
            "broken_reason": llm_result.get("reply_ar") or analysis.get("broken_reason") or "",
            "shatr_1": shatr_1,
            "shatr_2": shatr_2,
        }

    return {
        "is_broken": True,
        "poet_name": "غير معروف",
        "poem_meter": None,
        "era_id": 0,
        "theme_id": 0,
        "broken_reason": llm_result.get("reply_ar")
        or analysis.get("broken_reason")
        or "البيت مكسور في أكثر من تفعيلة ولا يتبع أي بحر",
        "shatr_1": shatr_1,
        "shatr_2": shatr_2,
    }


def build_fallback_llm_result(analysis: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Arabic fallback explanation when Gemini LLM is disabled or unavailable."""
    status = analysis.get("status")

    if status == "found_in_dataset" and analysis.get("match"):
        m = analysis["match"]
        meter_ar = m.get("meter_ar") or "غير محدد"
        poet = m.get("poet") or "غير معروف"
        era = m.get("era") or "غير معروف"
        theme = m.get("theme") or "غير معروف"
        details = [f"البيت سليم وموزون على بحر {meter_ar}"]
        if poet != "غير معروف":
            details.append(f"للشاعر {poet}")
        if era != "غير معروف":
            details.append(f"من {era}")
        if theme != "غير معروف":
            details.append(f"في غرض {theme}")
        reply = "، ".join(details) + "."
        out = {
            "case": "valid_in_dataset",
            "is_broken": False,
            "belongs_to_meter": True,
            "meter_ar": meter_ar,
            "poet_name": poet,
            "era": era,
            "theme": theme,
            "broken_word": None,
            "expected_tafeelah": None,
            "suggested_words": [],
            "reply_ar": reply,
            "source": "fallback",
        }
        out["tts_schema"] = build_tts_schema(analysis, out)
        return out

    if status == "exact":
        meters = analysis.get("meters") or []
        names = " أو ".join(m.get("meter_ar", "") for m in meters if m.get("meter_ar"))
        if analysis.get("need_another_bayt"):
            reply = f"البيت موزون ويحتمل أكثر من بحر ({names}). يُفضّل إدخال بيت آخر لتحديد البحر بدقة."
        else:
            tam_txt = " / ".join(meters[0].get("tam", [])) if meters else ""
            reply = f"البيت سليم وموزون على بحر {names}" + (f" ({tam_txt})." if tam_txt else ".")
        out = {
            "case": "valid_from_scansion",
            "is_broken": False,
            "belongs_to_meter": True,
            "meter_ar": names or None,
            "poet_name": "غير معروف",
            "era": "غير معروف",
            "theme": "غير معروف",
            "broken_word": None,
            "expected_tafeelah": None,
            "suggested_words": [],
            "reply_ar": reply,
            "source": "fallback",
        }
        out["tts_schema"] = build_tts_schema(analysis, out)
        return out

    if status == "near_miss":
        details_list = analysis.get("broken_details") or []
        d = details_list[0] if details_list else {}
        meter_ar = d.get("meter_ar") or ((analysis.get("meters") or [{}])[0].get("meter_ar")) or "غير محدد"
        expected_foot = d.get("expected_foot") or ""
        expected_bits = d.get("expected_foot_bits") or ""
        broken_words = d.get("broken_words") or []
        broken_word = " ".join(broken_words) if broken_words else None
        foot_pos = d.get("broken_foot_index_1based")
        shatr_idx = d.get("shatr_index")

        parts = [f"البيت مكسور في تفعيلة واحدة، وأقرب بحر له هو بحر {meter_ar}"]
        if broken_word:
            parts.append(f"والكلمة التي وقع فيها الكسر هي «{broken_word}»")
        elif shatr_idx and foot_pos:
            parts.append(f"في الشطر {shatr_idx} عند التفعيلة رقم {foot_pos}")
        if expected_foot:
            tf = f"{expected_foot} ({expected_bits})" if expected_bits else expected_foot
            parts.append(f"والمفروض أن تكون التفعيلة «{tf}»")

        out = {
            "case": "broken_single_tafeelah",
            "is_broken": True,
            "belongs_to_meter": True,
            "meter_ar": meter_ar,
            "poet_name": "غير معروف",
            "era": "غير معروف",
            "theme": "غير معروف",
            "broken_word": broken_word,
            "expected_tafeelah": expected_foot or None,
            "suggested_words": [],
            "reply_ar": "، ".join(parts) + ".",
            "source": "fallback",
        }
        out["tts_schema"] = build_tts_schema(analysis, out)
        return out

    if status == "not_in_dataset_needs_sequences":
        out = {
            "case": "needs_scansion",
            "is_broken": False,
            "belongs_to_meter": None,
            "meter_ar": None,
            "broken_word": None,
            "expected_tafeelah": None,
            "suggested_words": [],
            "reply_ar": "البيت غير موجود في قاعدة البيانات؛ يلزم تمريره على التشكيل والكتابة العروضية لتحديد بحره.",
            "source": "fallback",
        }
        out["tts_schema"] = build_tts_schema(analysis, out)
        return out

    reason = analysis.get("broken_reason") or "البيت مكسور في أكثر من تفعيلة ولا يتبع أي بحر من البحور الستة عشر."
    out = {
        "case": "broken_not_in_any_meter",
        "is_broken": True,
        "belongs_to_meter": False,
        "meter_ar": None,
        "poet_name": "غير معروف",
        "era": "غير معروف",
        "theme": "غير معروف",
        "broken_word": None,
        "expected_tafeelah": None,
        "suggested_words": [],
        "reply_ar": reason,
        "source": "fallback",
    }
    out["tts_schema"] = build_tts_schema(analysis, out)
    return out


def _build_prompt(analysis: dict[str, Any]) -> str:
    compact = _compact_analysis_for_prompt(analysis)
    schema_hint = {
        "case": "valid_in_dataset | valid_from_scansion | broken_single_tafeelah | broken_not_in_any_meter | needs_scansion",
        "is_broken": "boolean",
        "belongs_to_meter": "boolean or null",
        "meter_ar": "string or null",
        "broken_word": "string or null (الكلمة المكسورة بالعربي عند وجود كسر في تفعيلة واحدة)",
        "expected_tafeelah": "string or null (التفعيلة الصحيحة المطلوبة)",
        "suggested_words": ["كلمات عربية بديلة تناسب المعنى والوزن (3-5 كلمات في حالة broken_single_tafeelah)"],
        "reply_ar": "شرح واضح وكامل بالعربي للمستخدم يغطي المعلومات المطلوبة",
    }
    return (
        "البيانات المرجعية للتحليل:\n"
        f"{json.dumps(compact, ensure_ascii=False, indent=2)}\n\n"
        "أرجع JSON مطابقاً تماماً للهيكل التالي:\n"
        f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}"
    )


def analyze_with_llm(
    analysis: dict[str, Any],
    client=None,
    models: Optional[tuple[str, ...]] = None,
    use_llm: bool = True,
    fallback_on_missing_key: bool = True,
) -> dict[str, Any]:
    """Generate structured Arabic analysis + suggestions from lookup/scansion output via Gemini."""
    if not use_llm or analysis.get("status") == "not_in_dataset_needs_sequences":
        return build_fallback_llm_result(analysis)

    if client is None:
        try:
            client = create_llm_client()
        except EnvironmentError:
            if fallback_on_missing_key:
                return build_fallback_llm_result(analysis)
            raise

    env_model = os.environ.get("LLM_MODEL", "").strip()
    model_list = (env_model,) if env_model else (models or DEFAULT_LLM_MODELS)
    prompt = _build_prompt(analysis)

    last_err = None
    for model_name in model_list:
        try:
            from google.genai import types

            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            parsed = json.loads(resp.text)
            fallback = build_fallback_llm_result(analysis)
            merged = {**fallback, **parsed, "model": model_name, "source": "gemini"}
            # Enforce grounded invariants so the LLM can never override meter membership
            merged["is_broken"] = fallback["is_broken"]
            merged["belongs_to_meter"] = fallback["belongs_to_meter"]
            if fallback["case"] == "broken_not_in_any_meter":
                merged["case"] = "broken_not_in_any_meter"
                merged["meter_ar"] = None
            merged["tts_schema"] = build_tts_schema(analysis, merged)
            return merged
        except Exception as e:
            last_err = e
            codes = {
                getattr(e, "status_code", None),
                getattr(e, "code", None),
                getattr(getattr(e, "response", None), "status_code", None),
            }
            if 429 in codes or "429" in str(e):
                continue
            raise

    if fallback_on_missing_key:
        res = build_fallback_llm_result(analysis)
        res["llm_error"] = str(last_err)
        return res
    raise RuntimeError(f"All LLM models failed: {last_err}")
