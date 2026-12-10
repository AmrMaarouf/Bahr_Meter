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

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# ---------------------------------------------------------------- settings
PAUSE_SECONDS = 1.5          # a gap this long between two words ends a shatr (Whisper shrinks real silence)
RULES_DIR = r"D:\NLP Project\Bahr_Meter\Phase 2\rules"   # rules.py and learned_words.json live here
CONTINUE_AFTER_HIT = False   # leader's open question. False: a hit ends the chain (meter from the dataset).
                             # True: a hit also builds ML rows from the stored verse.
USE_LLM_ON_MISS = True       # deletion-only LLM on a lookup miss. Needs GROQ_API_KEY; without it the ASR text
                             # is kept and the flag "llm_failed" is added. Adds ~1.5-4 s per miss.
AUDIO_PATHS = [              # used when you press Run
    r"D:\NLP Project\test_audio\amr\amr01.m4a",
    r"D:\NLP Project\test_audio\amr\amr02.m4a",
    r"D:\NLP Project\test_audio\amr\amr03.m4a",
]

if RULES_DIR not in sys.path:      # appended, so the ASR folder's Grounding.py wins
    sys.path.append(RULES_DIR)

import ASR as asr
from ASR import transcribe_shatrs
from cleanup import llm_cleanup, resolve_repeats
from rules import build_row, check_row
from stored_verse import use_stored_verse


def load_models():
    """Load Whisper and the fuzzy lookup ONCE. Returns (model, lk) for process_audio."""
    import pandas as pd
    from faster_whisper import WhisperModel
    from fuzzy_lookup import FuzzyLookup, NEEDED, PARQUET_PATH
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


def process_audio(model, lk, path, llm_call=None):
    """model: WhisperModel, lk: FuzzyLookup (see load_models), path: the recording,
    llm_call: optional replacement for the LLM call (tests). Returns a dict:
      source          "dataset" (hit), "Salah" (miss) or "none" (no speech found)
      shatrs          the final shatr texts (stored text, plain, on a hit)
      asr_shatrs      the shatrs exactly as ASR heard them
      meters, meter_unique, meter_sources, sources_complete   (hit only, else None)
      rows            ML rows (miss, or hit with CONTINUE_AFTER_HIT), else None
      repeats         resolve_repeats info (decision; "alternative" when undecided)
      lookup          {score, second_score, decision}
      llm             llm_cleanup info, or None when it did not run
      flags           list of warnings
      audio_seconds, asr_seconds, seconds_after_asr"""
    flags = []
    t0 = time.perf_counter()
    shatrs, info = transcribe_shatrs(model, path, PAUSE_SECONDS)
    asr_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()

    out = {"path": path, "source": "none", "shatrs": [], "asr_shatrs": [s["text"] for s in shatrs],
           "n_shatrs": len(shatrs), "meters": None, "meter_unique": None, "meter_sources": None,
           "sources_complete": None, "rows": None, "repeats": None, "lookup": None, "llm": None,
           "flags": flags, "audio_seconds": round(float(info.duration), 1), "asr_seconds": round(asr_seconds, 2)}

    def finish():
        out["seconds_after_asr"] = round(time.perf_counter() - t1, 2)
        return out

    if not shatrs:
        flags.append("no_speech")
        return finish()
    if len(shatrs) != 2:                 # 3+: a hesitation longer than the pause. 1: the pause was not seen.
        flags.append(f"n_shatrs={len(shatrs)}")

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
    out["rows"] = _rows(texts, flags)
    return finish()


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
    print("loading ...")
    t = time.perf_counter()
    model, lk = load_models()
    print(f"loaded in {time.perf_counter() - t:.1f} s")
    for p in AUDIO_PATHS:
        show(process_audio(model, lk, p))