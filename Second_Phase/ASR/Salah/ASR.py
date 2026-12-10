"""
ASR.py -- transcribe a recording of verses and split it into shatrs at the pauses.

    pip install faster-whisper

1) put the path of a recording in AUDIO_PATH (phone voice recording is fine: wav / mp3 / m4a)
2) say each shatr, then stay silent 2-3 seconds before the next one
"""
import difflib # lib for text comparison
import os
import sys
import time

# ---------------------------------------------------------------- settings
_HERE = os.path.dirname(os.path.abspath(__file__))
_ASR_DIR = os.path.dirname(_HERE)
_DEFAULT_TEST_AUDIO = os.path.join(_HERE, "test_audio", "verse01.m4a")
AUDIO_PATH = _DEFAULT_TEST_AUDIO if os.path.exists(_DEFAULT_TEST_AUDIO) else r"D:\NLP Project\test_audio\verse01.m4a"
MODEL_SIZE = "large-v3"        # tiny / base / small / medium / large-v3


def _default_device_and_compute():
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


DEVICE, COMPUTE_TYPE = _default_device_and_compute()
PAUSE_SECONDS = 1.5            # a silence this long between two words ends a shatr
GROUNDING_DIR = _ASR_DIR if os.path.exists(os.path.join(_ASR_DIR, "Grounding.py")) else _HERE
for _p in (_HERE, GROUNDING_DIR):
    if _p not in sys.path:
        sys.path.append(_p)
REFERENCE = [
    "تركت خدود الغانيات وفوقها",
    "دموع تذيب الحسن في الأعين النجل",
]

from Grounding import normalize_for_lookup, strip_diacritics

def split_into_shatrs(words, pause=PAUSE_SECONDS):
    """
    words: a list of word objects returned by faster-whisper.
    Each object w has three attributes: w.word (the text),
    w.start (start time in seconds), and w.end (end time in seconds).
    """
    groups, cur = [], []
    """
    groups: the final list of shatrs (each shatr is a list of word objects).
    cur: the current shatr being built as we walk through the words.
    """
    for w in words:
        if cur and w.start - cur[-1].end >= pause:
            """
            - cur (the first check) ensures the current shatr isn't empty—on the very first word,
              there is no previous word cur[-1] to compare against.
            - w.start - cur[-1].end calculates the silence gap in seconds between 
                the end of the previous word (cur[-1].end) and 
                the start of the current word (w.start).
            - If that silence gap is >= pause, the speaker paused long enough to finish the shatr:
            """
            groups.append(cur) # Save the finished shatr
            cur = []           # Start a fresh empty shatr
        cur.append(w)
        # adds the current word w to cur
        # (either continuing the current shatr,
        # or as the first word of the new shatr).
    if cur:
        groups.append(cur)
        """
        After the loop finishes, the last shatr is still sitting in cur
         (because no word came after it to trigger a split). 
         if cur: saves that final shatr—and skips it if 
         words was completely empty.
        """
    return [{"text": " ".join("".join(w.word for w in g).split()),
             "start": g[0].start, "end": g[-1].end} for g in groups]


def transcribe_shatrs(model, audio, pause=PAUSE_SECONDS):
    """
    model: the already-loaded WhisperModel object
     (loaded once at startup so it doesn't need reload it for every audio clip).
    audio: the path to the audio file.
    """
    segments, info = model.transcribe(
    # segments (a lazy generator of transcribed chunks)
    # info (audio metadata, such as info.duration in seconds).
        audio,
        language="ar",
        beam_size=5,                       # Explores the top 5 possible word sequences at each step instead of just 1, which improves accuracy.
        word_timestamps=True,              # Calculates .start and .end times for every word
                                           # (without this, seg.words would be None and we couldn't detect pauses).
        vad_filter=False,                  # Disables the built-in Voice Activity Detector (VAD) filter,
                                           # cause of deleting whole shatrs issue
        condition_on_previous_text=False,  # Stops Whisper from feeding its previous output back as context for the next chunk
                                           # this helps prevent repetition loops and hallucinations.
    )
    words = [w for seg in segments for w in (seg.words or [])]
    """
    Because segments is a generator, model.transcribe(...) hasn't actually done the heavy ASR work yet—it only runs as you loop over segments.
    This nested list comprehension loops through every segment seg and every word w inside seg.words, flattening all words from the whole recording into one list words.
    (seg.words or []) is a safety guard in case a segment has seg.words == None (looping over None would crash).
    """

    print("gaps:", [round(b.start - a.end, 2) for a, b in zip(words, words[1:])])
    return split_into_shatrs(words, pause), info
"""
    zip(words, words[1:]) pairs each word a with the word immediately after it b.
    round(b.start - a.end, 2) computes the silence gap 
    (in seconds, rounded to 2 decimal places) between every pair of consecutive words and prints the list. 
    This is a diagnostic print so you can see the actual gaps Whisper outputs and tune PAUSE_SECONDS.
"""

def similarity(a, b):
    """
    measures how close two Arabic strings are,
    returning a number from 0.0 (completely different) to
    1.0 (identical after normalization).
    """
    return difflib.SequenceMatcher(None, normalize_for_lookup(a), normalize_for_lookup(b)).ratio()


if __name__ == "__main__":
    from faster_whisper import WhisperModel

    print(f"loading {MODEL_SIZE} on {DEVICE} ({COMPUTE_TYPE}) ... the first run downloads the model")
    t0 = time.perf_counter()
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print(f"model loaded in {time.perf_counter() - t0:.1f} s\n")

    t0 = time.perf_counter()
    shatrs, info = transcribe_shatrs(model, AUDIO_PATH)
    took = time.perf_counter() - t0
    print(f"audio {info.duration:.1f} s, ASR took {took:.1f} s  (x{took / max(info.duration, 0.01):.2f} of real time)\n")

    for i, s in enumerate(shatrs, 1):
        print(f"[{i}] {s['start']:.1f}s -> {s['end']:.1f}s")
        print(f"    heard : {s['text']}")
        print(f"    lookup: {normalize_for_lookup(s['text'])}")
        if i <= len(REFERENCE):
            print(f"    similarity to what you read: {100 * similarity(s['text'], REFERENCE[i - 1]):.0f}%")
    if REFERENCE and len(shatrs) != len(REFERENCE):
        print(f"\nnote: you read {len(REFERENCE)} shatrs but {len(shatrs)} were found "
              f"(try a different PAUSE_SECONDS)")