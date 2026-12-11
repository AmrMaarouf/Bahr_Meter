"""
pipeline.py -- the chain: one recording in, what the next stage needs out.

    audio -> ASR shatrs (local Whisper) -> repeats (resolve_repeats) -> dataset lookup (find_verse)
      HIT  (score >= ACCEPT_SCORE): the stored verse + its meters. The LLM is skipped.
                                    CONTINUE_AFTER_HIT = True also builds ML rows from the stored verse.
      MISS                        : the ASR text -> optional deletion-only LLM -> build_row on each shatr.

    process_audio(model, lk, path) never raises on bad input: a step that fails keeps the earlier text and
    adds a FLAG, so a problem is visible instead of silently giving a wrong answer.

Put it in the ASR folder next to ASR.py, fuzzy_lookup.py, stored_verse.py, cleanup.py and Grounding.py.
It also needs rules.py + learned_words.json (RULES_DIR below). Keep ONE copy of Grounding.py.
Press Run to try it on the clips in AUDIO_PATHS.

PAUSE_SECONDS below is the pause setting for the chain: a gap between two words this long ends a shatr.
It is passed to ASR explicitly, so the value in ASR.py is NOT used by the chain.
"""
import os
import sys
import time
import webbrowser
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# ---------------------------------------------------------------- settings
_HERE = os.path.dirname(os.path.abspath(__file__))
_ASR_DIR = os.path.dirname(_HERE)
PAUSE_SECONDS = 1.5          # a gap this long between two words ends a shatr (Whisper shrinks real silence)
RULES_DIR = _HERE            # rules.py and learned_words.json live here
TEST_AUDIO_DIR = os.path.join(_HERE, "test_audio")
RESULTS_DIR = os.path.join(_HERE, "test_results")
AUDIO_EXTS = {".m4a", ".wav", ".mp3", ".ogg", ".flac", ".webm", ".aac"}
CONTINUE_AFTER_HIT = False   # leader's open question. False: a hit ends the chain (meter from the dataset).
                             # True: a hit also builds ML rows from the stored verse.
USE_LLM_ON_MISS = True       # stutter + phonetic-only LLM on a lookup miss. Uses GROQ_API_KEY or GEMINI_API_KEY (.env).
USE_IRAB_ON_MISS = True      # 100% deterministic local syntactic/morphological I'rab rules (>95% verified); NO LLM.

for _p in (_HERE, RULES_DIR, _ASR_DIR):
    if _p not in sys.path:
        sys.path.append(_p)


def discover_audio_paths(targets=None):
    """Return sorted audio file paths from targets (files/dirs) or default TEST_AUDIO_DIR."""
    sources = list(targets) if targets else [TEST_AUDIO_DIR]
    found = []
    for src in sources:
        p = Path(src)
        if p.is_file():
            found.append(str(p))
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in AUDIO_EXTS:
                    found.append(str(child))
    return found


AUDIO_PATHS = discover_audio_paths()

import ASR as asr
from ASR import transcribe_shatrs
from cleanup import _env_or_dotenv, llm_cleanup, resolve_repeats
from irab_analyzer import analyze_bayt_irab
from report_viewer import save_report
from rules import build_row, check_row
from stored_verse import use_stored_verse


def load_models():
    """Load Whisper and the fuzzy lookup ONCE. Returns (model, lk) for process_audio."""
    import pandas as pd
    from faster_whisper import WhisperModel
    from fuzzy_lookup import FuzzyLookup, NEEDED, PARQUET_PATH

    hf_token = _env_or_dotenv("HF_TOKEN")
    if hf_token and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = hf_token

    model = WhisperModel(asr.MODEL_SIZE, device=asr.DEVICE, compute_type=asr.COMPUTE_TYPE)
    lk = FuzzyLookup(pd.read_parquet(PARQUET_PATH, columns=NEEDED))
    return model, lk


def _rows(texts, flags):
    """ML rows (text / known / state) for each shatr. A shatr that cannot be built gets None + a flag."""
    rows = []
    for i, t in enumerate(texts, 1):
        row = build_row(" ".join(t.split()), training=False)
        if row is None or not check_row(row):
            flags.append(f"row_failed_shatr_{i}")
            rows.append(None)
        else:
            rows.append(row)
    return rows


def process_shatrs(asr_shatrs, lk, path="<text>", audio_seconds=0.0, asr_seconds=0.0, llm_call=None):
    """Run repeat resolution, fuzzy lookup, optional LLM cleanup, and rule-based I'rab + ML prep."""
    flags = []
    t1 = time.perf_counter()

    out = {"path": path, "source": "none", "shatrs": [], "asr_shatrs": list(asr_shatrs),
           "n_shatrs": len(asr_shatrs), "meters": None, "meter_unique": None, "meter_sources": None,
           "sources_complete": None, "poet": None, "rows": None, "repeats": None, "lookup": None,
           "llm": None, "irab": None, "flags": flags, "audio_seconds": round(float(audio_seconds), 1),
           "asr_seconds": round(float(asr_seconds), 2)}

    def finish():
        out["seconds_after_asr"] = round(time.perf_counter() - t1, 2)
        return out

    if not asr_shatrs:
        flags.append("no_speech")
        return finish()
    if len(asr_shatrs) != 2:             # 3+: a hesitation longer than the pause. 1: the pause was not seen.
        flags.append(f"n_shatrs={len(asr_shatrs)}")

    # repeats: only the dataset decides (a real repetition in a poem must stay)
    texts, removed, rinfo = resolve_repeats(out["asr_shatrs"], lk)
    out["repeats"] = {**rinfo, "removed": removed}
    if rinfo["decision"] == "collapsed":
        flags.append("repeats_removed")
    elif rinfo["decision"] == "undecided":
        flags.append("repeats_undecided")

    # dataset lookup on the whole verse
    res = lk.find_verse(" ".join(texts))
    out["lookup"] = {"score": res["score"], "second_score": res["second_score"], "decision": res["decision"]}
    if res["decision"] == "possible":
        flags.append("lookup_possible")
    hit = use_stored_verse(res)

    if hit:                                          # HIT: the stored verse, the LLM is skipped
        out["source"] = "dataset"
        out["shatrs"] = hit["shatrs_plain"]
        out["shatrs_stored"] = hit["shatrs"]
        out["meters"], out["meter_unique"] = hit["meters"], hit["meter_unique"]
        out["meter_sources"], out["sources_complete"] = hit["meter_sources"], hit["sources_complete"]
        out["poet"] = hit["poet"]
        flags.extend(hit["flags"])
        if CONTINUE_AFTER_HIT:
            out["rows"] = _rows(hit["shatrs_plain"], flags)
        return finish()

    out["source"] = "Salah"                            # MISS: the ASR text, cleaned
    if USE_LLM_ON_MISS:
        kw = {} if llm_call is None else {"call": llm_call}
        texts, linfo = llm_cleanup(texts, **kw)
        out["llm"] = linfo
        if linfo["error"]:
            flags.append("llm_failed")
        flags.extend(f"llm_rejected_shatr_{i + 1}" for i in linfo["rejected"])
    out["shatrs"] = texts
    if USE_IRAB_ON_MISS:
        irab_res = analyze_bayt_irab(texts)
        validated = []
        for i, r in enumerate(irab_res["rows"], 1):
            if r is None or not check_row(r):
                flags.append(f"row_failed_shatr_{i}")
                validated.append(None)
            else:
                validated.append(r)
        out["irab"] = {k: irab_res[k] for k in ("used_llm", "mode", "error", "shatrs", "words_by_shatr", "stats")}
        out["rows"] = validated
    else:
        out["rows"] = _rows(texts, flags)
    return finish()


def process_audio(model, lk, path, llm_call=None):
    """model: WhisperModel, lk: FuzzyLookup (see load_models), path: the recording,
    llm_call: optional replacement for tests."""
    t0 = time.perf_counter()
    shatrs, info = transcribe_shatrs(model, path, PAUSE_SECONDS)
    asr_seconds = time.perf_counter() - t0
    return process_shatrs(
        [s["text"] for s in shatrs],
        lk,
        path=path,
        audio_seconds=info.duration,
        asr_seconds=asr_seconds,
        llm_call=llm_call,
    )


def show(out):
    """Readable print (each Arabic line on its own line)."""
    print(f"\n=== {os.path.basename(out['path'])}")
    print(f"source: {out['source']}   shatrs: {out['n_shatrs']}   lookup: {out['lookup']}")
    print(f"audio {out['audio_seconds']} s | ASR {out['asr_seconds']} s | after ASR {out['seconds_after_asr']} s")
    print(f"flags: {out['flags']}")
    if out["meters"] is not None:
        print(f"meters: {out['meters']}  unique: {out['meter_unique']}  sources: {out['meter_sources']}")
    print("ASR heard:")
    for t in out["asr_shatrs"]:
        print(f"    {t}")
    print("final:")
    for t in out["shatrs"]:
        print(f"    {t}")
    if out["repeats"] and out["repeats"]["decision"] != "no_repeat":
        print(f"repeats: {out['repeats']['decision']}  removed: {out['repeats']['removed']}")
    if out["llm"]:
        print(f"llm: {out['llm']}")
    if out["rows"]:
        for i, r in enumerate(out["rows"], 1):
            print(f"row {i} state: {None if r is None else r['state']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    open_browser = "--no-open" not in args
    targets = [a for a in args if not a.startswith("--")]
    paths = discover_audio_paths(targets)

    if not paths:
        print(f"No audio files found. Put .m4a/.wav/.mp3 recordings in:\n  {TEST_AUDIO_DIR}")
        print("Or pass file/folder paths as arguments:\n  python Second_Phase/ASR/Salah/pipeline.py path/to/clip.m4a")
        raise SystemExit(0)

    print(f"loading Whisper ({asr.MODEL_SIZE} on {asr.DEVICE}/{asr.COMPUTE_TYPE}) + FuzzyLookup for {len(paths)} clip(s) ...", flush=True)
    t = time.perf_counter()
    model, lk = load_models()
    print(f"loaded in {time.perf_counter() - t:.1f} s", flush=True)

    results = []
    for p in paths:
        out = process_audio(model, lk, p)
        show(out)
        results.append(out)

    html_path, json_path = save_report(results, out_dir=RESULTS_DIR)
    print(f"\nVisual HTML report: {html_path}")
    print(f"JSON results:       {json_path}")
    if open_browser:
        webbrowser.open(Path(html_path).resolve().as_uri())