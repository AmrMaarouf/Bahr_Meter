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

DEFAULT_LLM_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash")

SYSTEM_INSTRUCTION = """أنت خبير عروض وشعر عربي متخصص في معالجة الكسور العروضية.
مهمتك الوحيدة عند وجود كسر في تفعيلة واحدة (`near_miss`) هي فحص الكلمة المكسورة، والتفعيلة المطلوبة، والتفعيلتين المجاورتين، ثم اقتراح من 3 إلى 5 كلمات عربية فصيحة ومشكولة بالكامل تحل محل الكلمة المكسورة وتناسب معنى البيت ووزنه.
التزم التزاماً صارماً بالقواعد التالية ولا تخترع أي بحر غير الموجود في JSON المدخل:
1. لكل خيار بحر في `repairs_needed`:
   - خذ الكلمة المكسورة (`broken_word`) والتفعيلة المطلوبة (`expected_foot` ووزنها `expected_foot_bits`) والتفعيلتين قبلها وبعدها (`prev_foot` و `next_foot`).
   - قاعدة حدود الكلمة والتفعيلة (`spills_across_feet=true`): إذا كانت التفعيلة المكسورة لا تطابق كلمة مستقلة بل هي *جزء* من كلمة تمتد إلى التفعيلة السابقة أو التالية — كما في: «وُلِدَ الْهُدَى فَالْكَائِنَاتُ ضِيَاءُ» حيث التقطيع «وُلِدَ لْهُدَا / فَلْكَائِنَا / تُ ضِيَاءُو» على «متفاعلن متفاعلن متفاعل» فتكون «فَلْكَائِنَا» جزءاً من كلمة «فالكائنات» بينما يذهب الحرف «تُ» إلى التفعيلة الثالثة «تُ ضِيَاءُو» — فلا تقترح أبداً مقطعاً ناقصاً؛ بل اقترح **كلمات عربية كاملة** تحل محل الكلمة الكاملة (مثل استبدال «فالكائنات» كاملة مع ضبط آخرها وحرف العطف إن كان متصلاً بها) بحيث تظل التفعيلة السابقة والتفعيلة اللاحقة سليمتين تماماً وتنضبط التفعيلة المكسورة على الوزن.
   - اقترح من 3 إلى 5 كلمات بديلة فقط لكل بحر مرشح (`suggested_words`) مضبوطة بالتشكيل ومناسبة لمعنى البيت.
2. أجب بصيغة JSON فقط بالمفاتيح المطلوبة."""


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


def _unique_broken_details(broken_details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep at most one best candidate per meter_id while preserving order."""
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for d in broken_details:
        mid = d.get("meter_id")
        if mid in seen:
            continue
        if mid is not None:
            seen.add(mid)
        out.append(d)
    return out


def _replace_word_in_shatr(shatr: str, broken_word: Optional[str], replacement: str) -> str:
    """Replace the target Arabic word inside a shatr cleanly while preserving spacing."""
    if not shatr or not broken_word or not replacement:
        return shatr
    tokens = shatr.split()
    for idx, tok in enumerate(tokens):
        if tok == broken_word:
            tokens[idx] = replacement
            return " ".join(tokens)
    from normalization import strip_diacritics as _strip_tashkeel

    bw_plain = _strip_tashkeel(broken_word).strip()
    for idx, tok in enumerate(tokens):
        if _strip_tashkeel(tok).strip() == bw_plain:
            tokens[idx] = replacement
            return " ".join(tokens)
    return shatr.replace(broken_word, replacement, 1)


def _compact_analysis_for_prompt(analysis: dict[str, Any]) -> dict[str, Any]:
    """Keep only the repair facts the LLM needs for `near_miss` word suggestions."""
    shatr_1 = analysis.get("asr_shatr_1", analysis.get("shatr_1", ""))
    shatr_2 = analysis.get("asr_shatr_2", analysis.get("shatr_2", ""))
    repairs_needed = []
    for d in _unique_broken_details(analysis.get("broken_details") or []):
        repairs_needed.append({
            "meter_id": d.get("meter_id"),
            "meter_ar": d.get("meter_ar"),
            "shatr_index": d.get("shatr_index"),
            "shatr_text": d.get("shatr_text"),
            "expected_feet": d.get("expected_feet", []),
            "broken_foot_index_1based": d.get("broken_foot_index_1based"),
            "expected_foot": d.get("expected_foot"),
            "expected_foot_bits": d.get("expected_foot_bits"),
            "prev_foot": d.get("prev_foot"),
            "next_foot": d.get("next_foot"),
            "broken_word": " ".join(d.get("broken_words") or []) or None,
            "broken_word_details": d.get("broken_word_details", []),
            "spills_across_feet": bool(d.get("spills_across_feet", False)),
        })
    return {
        "status": analysis.get("status"),
        "shatr_1": shatr_1,
        "shatr_2": shatr_2,
        "repairs_needed": repairs_needed,
    }


def build_tts_schema(analysis: dict[str, Any], llm_result: dict[str, Any]) -> dict[str, Any]:
    """Build unified schema (verse + tafeelah from dataset + metadata) compatible with tts_engine.py."""
    status = analysis.get("status")
    shatr_1 = analysis.get("asr_shatr_1", analysis.get("shatr_1", ""))
    shatr_2 = analysis.get("asr_shatr_2", analysis.get("shatr_2", ""))
    tafeelah = analysis.get("tafeelah")

    if status == "found_in_dataset" and analysis.get("match"):
        m = analysis["match"]
        s1 = m.get("shatr_1") or shatr_1
        s2 = m.get("shatr_2") or shatr_2
        return {
            "case": "valid_in_dataset",
            "status": status,
            "is_broken": False,
            "poet_name": m.get("poet") or "غير معروف",
            "poem_meter": m.get("meter_id") or m.get("meter_ar"),
            "meter_ar": m.get("meter_ar"),
            "era_id": m.get("era_id", 0),
            "era": m.get("era") or "غير معروف",
            "theme_id": m.get("theme_id", 0),
            "theme": m.get("theme") or "غير معروف",
            "shatr_1": s1,
            "shatr_2": s2,
            "bayt": f"{s1}\n{s2}".strip(),
            "tafeelah": tafeelah,
            "llm_note": llm_result.get("reply_ar", ""),
        }

    if status == "exact":
        meters = analysis.get("meters") or []
        mid = meters[0]["meter_id"] if len(meters) == 1 else (meters[0]["meter_ar"] if meters else None)
        meter_ar = " أو ".join(m.get("meter_ar", "") for m in meters if m.get("meter_ar")) or None
        return {
            "case": "valid_from_scansion",
            "status": status,
            "is_broken": False,
            "poet_name": "غير معروف",
            "poem_meter": mid,
            "meter_ar": meter_ar,
            "era_id": 0,
            "era": "غير معروف",
            "theme_id": 0,
            "theme": "غير معروف",
            "shatr_1": shatr_1,
            "shatr_2": shatr_2,
            "bayt": f"{shatr_1}\n{shatr_2}".strip(),
            "tafeelah": tafeelah,
            "llm_note": llm_result.get("reply_ar", ""),
        }

    if status == "near_miss":
        meters = analysis.get("meters") or []
        mid = meters[0]["meter_id"] if meters else None
        meter_ar = " أو ".join(m.get("meter_ar", "") for m in meters if m.get("meter_ar")) or None
        if tafeelah is None and analysis.get("broken_details"):
            d0 = analysis["broken_details"][0]
            tafeelah = {
                "meter_id": d0.get("meter_id"),
                "meter_ar": d0.get("meter_ar"),
                "expected_feet": d0.get("expected_feet"),
                "feet": d0.get("expected_feet"),
                "source": "tafeelah_dataset_near_miss",
            }
        return {
            "case": "broken_single_tafeelah",
            "status": status,
            "is_broken": True,
            "poet_name": "غير معروف",
            "poem_meter": mid,
            "meter_ar": meter_ar,
            "era_id": 0,
            "era": "غير معروف",
            "theme_id": 0,
            "theme": "غير معروف",
            "broken_reason": llm_result.get("reply_ar") or analysis.get("broken_reason") or "",
            "shatr_1": shatr_1,
            "shatr_2": shatr_2,
            "bayt": f"{shatr_1}\n{shatr_2}".strip(),
            "tafeelah": tafeelah,
        }

    return {
        "case": llm_result.get("case", "broken_not_in_any_meter"),
        "status": status,
        "is_broken": True,
        "poet_name": "غير معروف",
        "poem_meter": None,
        "meter_ar": None,
        "era_id": 0,
        "era": "غير معروف",
        "theme_id": 0,
        "theme": "غير معروف",
        "broken_reason": llm_result.get("reply_ar")
        or analysis.get("broken_reason")
        or "البيت مكسور في أكثر من تفعيلة ولا يتبع أي بحر",
        "shatr_1": shatr_1,
        "shatr_2": shatr_2,
        "bayt": f"{shatr_1}\n{shatr_2}".strip(),
        "tafeelah": None,
    }


build_verse_schema = build_tts_schema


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
        details_list = _unique_broken_details(analysis.get("broken_details") or [])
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

        repairs_by_meter = [
            {
                "meter_id": det.get("meter_id"),
                "meter_ar": det.get("meter_ar"),
                "shatr_index": det.get("shatr_index"),
                "shatr_text": det.get("shatr_text"),
                "broken_word": " ".join(det.get("broken_words") or []) or None,
                "broken_foot_index_1based": det.get("broken_foot_index_1based"),
                "expected_tafeelah": det.get("expected_foot"),
                "expected_foot_bits": det.get("expected_foot_bits"),
                "expected_feet": det.get("expected_feet", []),
                "spills_across_feet": bool(det.get("spills_across_feet", False)),
                "suggested_words": [],
                "repaired_shatrs": [],
            }
            for det in details_list
        ]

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
            "repairs_by_meter": repairs_by_meter,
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
        "broken_word": "string (الكلمة المكسورة كاملة من الشطر)",
        "expected_tafeelah": "string (التفعيلة الصحيحة المطلوبة)",
        "suggested_words": ["من 3 إلى 5 كلمات عربية كاملة ومشكولة بديلة للبحر الأول"],
        "repairs_by_meter": [
            {
                "meter_id": "int",
                "meter_ar": "string",
                "broken_word": "string (الكلمة الكاملة المراد استبدالها)",
                "expected_tafeelah": "string",
                "suggested_words": ["من 3 إلى 5 كلمات عربية كاملة ومشكولة تحافظ على المعنى والتفعيلات السابقة واللاحقة"],
            }
        ],
        "reply_ar": "شرح مختصر بالعربية يوضح الكلمة المكسورة والتفعيلة المطلوبة والكلمات المقترحة",
    }
    return (
        "البيانات المرجعية للتحليل:\n"
        f"{json.dumps(compact, ensure_ascii=False, indent=2)}\n\n"
        "أرجع JSON مطابقاً للهيكل التالي:\n"
        f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}"
    )


def _finalize_near_miss_repairs(
    analysis: dict[str, Any],
    fallback: dict[str, Any],
    parsed: dict[str, Any],
) -> dict[str, Any]:
    """Attach repaired shatrs and per-meter suggestions consistently."""
    merged = {**fallback, **parsed}
    fallback_repairs = fallback.get("repairs_by_meter") or []
    parsed_repairs = parsed.get("repairs_by_meter") or []

    parsed_by_mid = {r.get("meter_id"): r for r in parsed_repairs if r.get("meter_id") is not None}
    parsed_by_name = {r.get("meter_ar"): r for r in parsed_repairs if r.get("meter_ar")}

    enriched: list[dict[str, Any]] = []
    for idx, fb in enumerate(fallback_repairs):
        pr = parsed_by_mid.get(fb.get("meter_id")) or parsed_by_name.get(fb.get("meter_ar"))
        if pr is None and idx == 0:
            pr = {
                "broken_word": parsed.get("broken_word"),
                "expected_tafeelah": parsed.get("expected_tafeelah"),
                "suggested_words": parsed.get("suggested_words") or [],
            }
        bw = (pr or {}).get("broken_word") or fb.get("broken_word")
        et = (pr or {}).get("expected_tafeelah") or fb.get("expected_tafeelah")
        sugs = list((pr or {}).get("suggested_words") or [])[:5]
        shatr_txt = fb.get("shatr_text") or ""
        repaired_shatrs = [
            _replace_word_in_shatr(shatr_txt, bw, w)
            for w in sugs
        ]
        enriched.append({
            **fb,
            "broken_word": bw,
            "expected_tafeelah": et,
            "suggested_words": sugs,
            "repaired_shatrs": repaired_shatrs,
        })

    if enriched:
        merged["repairs_by_meter"] = enriched
        if not merged.get("broken_word"):
            merged["broken_word"] = enriched[0].get("broken_word")
        if not merged.get("expected_tafeelah"):
            merged["expected_tafeelah"] = enriched[0].get("expected_tafeelah")
        if not merged.get("suggested_words"):
            merged["suggested_words"] = enriched[0].get("suggested_words", [])
    return merged


def analyze_with_llm(
    analysis: dict[str, Any],
    client=None,
    models: Optional[tuple[str, ...]] = None,
    use_llm: bool = True,
    fallback_on_missing_key: bool = True,
) -> dict[str, Any]:
    """Generate schema deterministically for all cases; call Gemini LLM only for `near_miss` word repairs."""
    fallback = build_fallback_llm_result(analysis)
    if not use_llm or analysis.get("status") != "near_miss":
        return fallback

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
            merged = _finalize_near_miss_repairs(analysis, fallback, parsed)
            merged["model"] = model_name
            merged["source"] = "gemini"
            # Enforce grounded invariants so the LLM can never override meter membership
            merged["is_broken"] = fallback["is_broken"]
            merged["belongs_to_meter"] = fallback["belongs_to_meter"]
            merged["case"] = fallback["case"]
            merged["tts_schema"] = build_tts_schema(analysis, merged)
            return merged
        except Exception as e:
            last_err = e
            codes = {
                getattr(e, "status_code", None),
                getattr(e, "code", None),
                getattr(getattr(e, "response", None), "status_code", None),
            }
            if 429 in codes or 404 in codes or "429" in str(e) or "404" in str(e):
                continue
            raise

    if fallback_on_missing_key:
        res = build_fallback_llm_result(analysis)
        res["llm_error"] = str(last_err)
        return res
    raise RuntimeError(f"All LLM models failed: {last_err}")
