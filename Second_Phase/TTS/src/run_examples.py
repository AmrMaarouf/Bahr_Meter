"""
run_examples.py -- Generate live end-to-end demonstrations + TTS audio for all cases
of Amr's Bahr_Meter interactive pipeline + Burai TTS persona.

Two fast decoupled stages (or run together):
  1. `--schemas-only`: Load full Roaa + Salah + Layla + live Gemini LLM, run all scenarios
     (Greeting, Case 1, Case 2, Case 3, Case 4a, Case 4b, Case 5) and write
     `Second_Phase/Amr/examples_audio/examples_summary.json`.
  2. `--tts-only`: Read `examples_summary.json` and synthesize each WAV file cleanly
     into `Second_Phase/Amr/examples_audio/` without reloading the 2.37M-row index.
"""

import argparse
import json
import sys
import time
from pathlib import Path

TTS_SRC = Path(__file__).resolve().parent
if str(TTS_SRC) not in sys.path:
    sys.path.insert(0, str(TTS_SRC))

from bahr_pipeline import BahrEngine, BahrSession, REPO_ROOT  # noqa: E402
import llm_analyzer  # noqa: E402
import tts_engine  # noqa: E402


OUT_DIR = TTS_SRC.parent / "examples_audio"
SUMMARY_PATH = OUT_DIR / "examples_summary.json"


def _check_second_shatr_ambig(engine: BahrEngine) -> tuple[str, str]:
    s1 = "يا صديقي لا تبتئس عندنا"
    candidates = [
        "يا عزيزي لا تبتئس في الهوى",
        "يا رفيقي لا تبتئس بالسهر",
        "يا شقيقي لا تبتئس في الدجى",
        "يا صديقي لا تبتئس بالمنى",
    ]
    for cand in candidates:
        scan = engine.scan_bayt(s1, cand)
        res = engine.roaa.analyze(
            s1, cand, seq1=scan.seq_1, seq2=scan.seq_2,
            word_bits1=scan.word_bits_1, word_bits2=scan.word_bits_2,
            use_lookup=False,
        )
        if res.get("status") == "exact" and len(res.get("meter_ids") or []) > 1:
            return s1, cand
    return s1, s1


def generate_schemas() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading full local engine (Roaa lookup + tafeelah + Salah I'rab + Layla BiLSTM)...", flush=True)
    engine = BahrEngine.from_local(repo_root=REPO_ROOT)
    engine.llm_client = llm_analyzer.create_llm_client(timeout_ms=60_000)

    summary: dict = {}

    # Case 0: Watch Opening Greeting (Burai + Arwah Al-Maani)
    s0 = BahrSession(engine=engine, use_llm=False)
    c0 = s0.greet(generate_tts=False)
    summary["case_0_greeting"] = {
        "audio_filename": "case0_greeting_burai.wav",
        "case": c0["case"],
        "reply_ar": c0["reply_ar"],
        "tts_schema": c0["schema"],
    }

    # Case 1: Found in dataset -> Confirm -> Full info + tafeelah
    s1 = BahrSession(engine=engine, use_llm=False)
    c1_t1 = s1.start("قفا نبك من ذكرى حبيب ومنزل", "بسقط اللوى بين الدخول فحومل", generate_tts=False)
    c1_t2 = s1.reply("آه هو ده", generate_tts=False)
    summary["case_1"] = {
        "input": ["قفا نبك من ذكرى حبيب ومنزل", "بسقط اللوى بين الدخول فحومل"],
        "turn_1": {
            "audio_filename": "case1_turn1_confirm.wav",
            "case": c1_t1["case"],
            "reply_ar": c1_t1["reply_ar"],
            "tts_schema": {**c1_t1["schema"], "case": "case_1_dataset_confirm", "end_episode": False, "suppress_recitation": True},
        },
        "turn_2_user": "آه هو ده",
        "turn_2": {
            "audio_filename": "case1_turn2_confirmed_info.wav",
            "case": c1_t2["case"],
            "reply_ar": c1_t2["reply_ar"],
            "tts_schema": {**c1_t2["schema"], "case": "case_1_dataset_confirmed", "end_episode": True},
        },
    }

    # Case 2: Unseen exact single meter
    s2 = BahrSession(engine=engine, use_llm=False)
    c2 = s2.start("سما في سماء العلم مجد بلادنا", "فأشرق نور الحق في كل موكب", generate_tts=False)
    summary["case_2"] = {
        "input": ["سما في سماء العلم مجد بلادنا", "فأشرق نور الحق في كل موكب"],
        "audio_filename": "case2_unseen_single_meter.wav",
        "case": c2["case"],
        "reply_ar": c2["reply_ar"],
        "tts_schema": {**c2["schema"], "case": "case_2_unseen_single_meter", "end_episode": True},
    }

    # Case 3: Ambiguous multi-meter -> Interactive intersection
    c3_s1, c3_s2 = _check_second_shatr_ambig(engine)
    s3 = BahrSession(engine=engine, use_llm=False)
    c3_t1 = s3.start(c3_s1, c3_s2, generate_tts=False)
    c3_t2_input = ("يا نديم الصباح هات الغنا", "في ظلال الربيع يحلو الهنا")
    c3_t2 = s3.reply(c3_t2_input, generate_tts=False)
    summary["case_3"] = {
        "turn_1_input": [c3_s1, c3_s2],
        "turn_1": {
            "audio_filename": "case3_turn1_ambiguous_ask_bayt.wav",
            "case": c3_t1["case"],
            "reply_ar": c3_t1["reply_ar"],
            "tts_schema": {
                **c3_t1["schema"],
                "case": "case_3_multi_meter_ask_next",
                "end_episode": False,
                "suppress_recitation": True,
                "turn_index": 1,
                "candidate_meters": [m.get("meter_id") or m.get("meter_ar") for m in c3_t1["analysis"].get("meters", [])],
            },
        },
        "turn_2_input": list(c3_t2_input),
        "turn_2": {
            "audio_filename": "case3_turn2_intersection_resolved.wav",
            "case": c3_t2["case"],
            "reply_ar": c3_t2["reply_ar"],
            "tts_schema": {
                **c3_t2["schema"],
                "case": "case_3_intersection_resolved",
                "end_episode": True,
                "verses": [{"shatr_1": b["shatr_1"], "shatr_2": b["shatr_2"]} for b in s3.bayts_history],
            },
        },
    }

    # Case 4a: Near miss 1 meter cross-foot + live Gemini LLM
    s4a = BahrSession(engine=engine, use_llm=True)
    c4a = s4a.start("ولد الهدى والروضات ضياء", "وفم الحياة تبسم وثناء", use_fuzzy=False, generate_tts=False)
    if c4a.get("state") == "awaiting_dataset_confirmation":
        c4a = s4a.reply("لأ مش هو", generate_tts=False)
    summary["case_4a_single_meter_cross_foot"] = {
        "input": ["ولد الهدى والروضات ضياء", "وفم الحياة تبسم وثناء"],
        "audio_filename": "case4a_near_miss_1_meter_cross_foot.wav",
        "case": c4a["case"],
        "reply_ar": c4a["reply_ar"],
        "repairs_by_meter": (c4a.get("llm_result") or {}).get("repairs_by_meter"),
        "tts_schema": {
            **c4a["schema"],
            "case": c4a["case"],
            "end_episode": True,
            "shatr_1": "ولد الهدى والروضات ضياء",
            "shatr_2": "وفم الحياة تبسم وثناء",
        },
    }

    # Case 4b: Near miss 2 candidate meters + live Gemini LLM
    s4b = BahrSession(engine=engine, use_llm=True)
    c4b = s4b.start("يا رفيقي قد تبتئس عندنا", c3_s1, use_fuzzy=False, generate_tts=False)
    summary["case_4b_two_meters"] = {
        "input": ["يا رفيقي قد تبتئس عندنا", c3_s1],
        "audio_filename": "case4b_near_miss_2_meters.wav",
        "case": c4b["case"],
        "reply_ar": c4b["reply_ar"],
        "repairs_by_meter": c4b["llm_result"].get("repairs_by_meter"),
        "tts_schema": {
            **c4b["schema"],
            "case": c4b["case"],
            "end_episode": True,
            "shatr_1": "يا رفيقي قد تبتئس عندنا",
            "shatr_2": c3_s1,
        },
    }

    # Case 5: Broken in >1 tafeelah (rejection, no LLM)
    s5 = BahrSession(engine=engine, use_llm=False)
    c5 = s5.start("هذا كلام غير موزون أبدا في كل شيء", "ولا يوافق أي بحر من بحور الشعر العربي", use_fuzzy=False, generate_tts=False)
    summary["case_5"] = {
        "input": ["هذا كلام غير موزون أبدا في كل شيء", "ولا يوافق أي بحر من بحور الشعر العربي"],
        "audio_filename": "case5_broken_rejected.wav",
        "case": c5["case"],
        "reply_ar": c5["reply_ar"],
        "tts_schema": {**c5["schema"], "case": "case_5_broken_multi_tafeelah", "end_episode": True},
    }

    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved schemas & live LLM outputs to:", SUMMARY_PATH, flush=True)
    return summary


def _synth_item(label: str, filename: str, schema: dict) -> str:
    target = OUT_DIR / filename
    if target.exists() and target.stat().st_size > 1000:
        print(f"[{label}] already exists -> {target}", flush=True)
        return str(target)
    for attempt in range(1, 4):
        try:
            print(f"[{label}] generating {filename} (attempt {attempt})...", flush=True)
            generated = tts_engine.respond_with_tts_sync(
                schema=schema,
                out_dir=OUT_DIR,
                recite_if_broken=False,
                output_format="wav",
            )
            if target.exists():
                target.unlink()
            generated.rename(target)
            print(f"[{label}] saved -> {target} ({target.stat().st_size} bytes)", flush=True)
            return str(target)
        except Exception as exc:
            print(f"[{label}] warning: {exc}", flush=True)
            if attempt < 3:
                time.sleep(20)
            else:
                raise
    return str(target)


def generate_audio(summary: dict, filter_key: str = "all") -> None:
    tts_engine.MODELS = ["gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"]
    items = [
        ("case_0", summary["case_0_greeting"]["audio_filename"], summary["case_0_greeting"]["tts_schema"]),
        ("case_1_t1", summary["case_1"]["turn_1"]["audio_filename"], summary["case_1"]["turn_1"]["tts_schema"]),
        ("case_1_t2", summary["case_1"]["turn_2"]["audio_filename"], summary["case_1"]["turn_2"]["tts_schema"]),
        ("case_2", summary["case_2"]["audio_filename"], summary["case_2"]["tts_schema"]),
        ("case_3_t1", summary["case_3"]["turn_1"]["audio_filename"], summary["case_3"]["turn_1"]["tts_schema"]),
        ("case_3_t2", summary["case_3"]["turn_2"]["audio_filename"], summary["case_3"]["turn_2"]["tts_schema"]),
        ("case_4a", summary["case_4a_single_meter_cross_foot"]["audio_filename"], summary["case_4a_single_meter_cross_foot"]["tts_schema"]),
        ("case_4b", summary["case_4b_two_meters"]["audio_filename"], summary["case_4b_two_meters"]["tts_schema"]),
        ("case_5", summary["case_5"]["audio_filename"], summary["case_5"]["tts_schema"]),
    ]
    for label, fname, schema in items:
        if filter_key != "all" and label != filter_key:
            continue
        _synth_item(label, fname, schema)
        time.sleep(3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schemas-only", action="store_true")
    parser.add_argument("--tts-only", action="store_true")
    parser.add_argument("--only", type=str, default="all", help="Synthesize only a specific audio label")
    args = parser.parse_args()

    if args.tts_only:
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        generate_audio(summary, filter_key=args.only)
        return

    summary = generate_schemas()
    if not args.schemas_only:
        generate_audio(summary, filter_key=args.only)


if __name__ == "__main__":
    main()
