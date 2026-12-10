"""
cleanup.py -- fix what a reciter's stutter / false start / phonetic ASR slip does to the ASR text.

    pip install rapidfuzz                  (the LLM call uses only the standard library)
"""
import difflib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_ASR_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _ASR_DIR):
    if _p not in sys.path:
        sys.path.append(_p)

try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - stdlib fallback if rapidfuzz is absent
    class _FallbackFuzz:
        @staticmethod
        def ratio(a, b):
            if not a and not b:
                return 100.0
            return 100.0 * difflib.SequenceMatcher(None, a, b).ratio()

    fuzz = _FallbackFuzz()

from Grounding import normalize_for_lookup, strip_diacritics

# ---------------------------------------------------------------- settings
# used by repeat_kind / collapse_repeats
REPEAT_SIMILARITY = 100
"""
Two neighboring words only count as a repeat if they are 100% identical
(after normalize_for_lookup). 
Testing on the dataset showed that lowering this to 80 accidentally changed 1.1% of real shatrs
 by merging distinct words that merely looked similar.
"""

MIN_FRAGMENT = 99
"""
Minimum length for a word to count as a prefix false-start "speaker begins saying a word, stops halfway, and then immediately says the full word".
Setting it to 99 turns fragment matching off in repeat_kind, 
because real short Arabic words are often prefixes of the word right after them.
"""

# used by candidate_kind / resolve_repeats
CANDIDATE_SIMILARITY = 80
"""
Any two neighboring words (at least 3 letters each) with >= 80% similarity are flagged as 
a candidate repeat to test against the dataset.
"""

CANDIDATE_MIN_FRAGMENT = 3
"""
Any word of at least 3 letters that is a prefix of the next word is flagged as a candidate 
false start to test against the dataset.
"""

# used by resolve_repeats
MAX_CANDIDATES = 4
"""
Tests at most 4 suspicious pairs of consecutive words per verse. 
Each candidate test requires one FuzzyLookup search (~1 second),
so this caps the worst-case runtime.
"""

SKIP_BELOW = 60
"""
If the raw (uncleaned) verse scores below 60 in FuzzyLookup, 
it is nowhere near any verse in the dataset
stop immediately and don't waste time testing candidates.
"""

UNDECIDED_BELOW = 70
"""
Even after testing drops, if the best score is still below 70, 
the verse isn't in the dataset—mark it "undecided" and leave the ASR text untouched.
"""

# used by llm_cleanup
LLM_MAX_DELETIONS = 2
"""
The LLM may delete at most 2 words from a single shatr. 
If it tries to delete 3 or more words, 
llm_cleanup rejects the edit for that shatr and keeps the original ASR text.
"""

LLM_MAX_REPLACEMENTS = 2
"""
The LLM may replace at most 2 phonetically close ASR-corrupted words per shatr
(e.g. كسورة -> قسورة). Any distant/unrelated word change is rejected.
"""

PHONETIC_MIN_RATIO = 80
"""Minimum similarity (0-100) between phonetic skeletons for len >= 4 replacements."""

RAW_MIN_RATIO = 55
"""Minimum normalize_for_lookup character similarity (0-100) for a replacement."""

# Fold common Arabic Whisper ASR consonant / hamza-seat confusions into one skeleton.
_PHONETIC_TRANS = str.maketrans({
    "\u0642": "\u0643",  # ق -> ك (قسورة / كسورة)
    "\u0637": "\u062A",  # ط -> ت
    "\u0635": "\u0633",  # ص -> س
    "\u062B": "\u0633",  # ث -> س
    "\u0630": "\u0632",  # ذ -> ز
    "\u0636": "\u0632",  # ض -> ز
    "\u0638": "\u0632",  # ظ -> ز
    "\u062D": "\u0647",  # ح -> ه
    "\u0626": "\u064A",  # ئ -> ي
    "\u0624": "\u0648",  # ؤ -> و
})

# ---------------------------------------------------------------- 1) rules
def _kind(a, b, similarity, min_fragment):
    na, nb = normalize_for_lookup(a), normalize_for_lookup(b)
    """
    Takes two neighboring words (a then b) plus two thresholds (similarity and min_fragment).
    Normalizes both words with normalize_for_lookup 
    (strips diacritics/punctuation and unifies letter variants) into na and nb so minor spelling differences don't hide a match.
    """
    if not na or not nb:
        return None # if either word is empty after cleaning (for example, it was just punctuation), return None.
    if na == nb or (len(na) >= 3 and len(nb) >= 3 and fuzz.ratio(na, nb) >= similarity):
        return "repeat"
    """
    Returns "repeat" if:
    na == nb: the two words are identical after normalization (works for any word length), or
    Both words have at least 3 letters (so tiny 1–2 letter words aren't fuzzily confused with each other) 
    and their fuzz.ratio similarity is >= similarity.
    """
    if len(na) >= min_fragment and len(na) < len(nb) and nb.startswith(na):
        return "fragment"
    """
    Returns "fragment" (a false start) if:
n   a is at least min_fragment letters long,
n   a is strictly shorter than nb, and
n   b begins with na (nb.startswith(na)).
    """
    return None # If none of the above matched, returns None (the two words are unrelated).


def repeat_kind(a, b):
    """a was said, then b right after it. Returns "repeat", "fragment" or None (strict settings)."""
    return _kind(a, b, REPEAT_SIMILARITY, MIN_FRAGMENT)


def candidate_kind(a, b):
    """Same question with LOOSE settings. Almost every hit is a real pair of different words, so a
    candidate is never removed on its own: resolve_repeats lets the dataset decide."""
    return _kind(a, b, CANDIDATE_SIMILARITY, CANDIDATE_MIN_FRAGMENT)


def collapse_repeats(words):
    """words: list of strings of ONE shatr. Returns (new_words, removed) with removed = [(kind, dropped, kept)].
    The last copy is kept, because the reciter's last attempt is the one they meant."""
    out, removed = [], []
    for w in words:
        kind = repeat_kind(out[-1], w) if out else None
        if kind:
            removed.append((kind, out[-1], w))
            out[-1] = w
        else:
            out.append(w)
    return out, removed


# ---------------------------------------------------------------- 1b) repeats, decided by the dataset
def exact_collapse(words):
    """Only IDENTICAL neighbours (after normalization). Returns (new_words, removed). Keeps the last copy."""
    out, removed = [], []
    for w in words:
        key = normalize_for_lookup(w)
        if out and key and normalize_for_lookup(out[-1]) == key:
            removed.append(("repeat", out[-1], w))
            out[-1] = w
        else:
            out.append(w)
    return out, removed


def resolve_repeats(shatrs, lookup):
    """shatrs: ASR shatr strings, NOT collapsed. lookup: a FuzzyLookup.
    Finds neighbouring words that look like a stutter (identical, near-identical, or a false start) and tests
    each against the dataset: the first copy is dropped only if the verse then matches BETTER. A repetition the
    poet really wrote (قد قد) or two real words that merely look alike (بين بينا) lower the score, so they stay.
    Returns (shatrs_out, removed, info). info["decision"]:
      "no_repeat"  nothing suspicious, no extra lookup
      "collapsed"  at least one repeat removed because the dataset matched better without it
      "kept"       suspicious pairs found, the dataset preferred the text as said
      "undecided"  the verse is not in the dataset: text untouched; info["alternative"] holds the version without
                   identical repeats (if there is one) so a later step (e.g. meter fit) can try both."""
    toks = [s.split() for s in shatrs]
    cands = [(i, j) for i, t in enumerate(toks) for j in range(len(t) - 1)
             if candidate_kind(t[j], t[j + 1])]
    if not cands:
        return list(shatrs), [], {"decision": "no_repeat"}

    def build(dropped):
        return [" ".join(w for j, w in enumerate(t) if (i, j) not in dropped) for i, t in enumerate(toks)]

    def score(texts):
        return lookup.find_verse(" ".join(texts))["score"]

    raw = score(shatrs)
    info = {"raw_score": raw, "n_candidates": len(cands)}
    exact = {(i, j) for i, j in cands if normalize_for_lookup(toks[i][j]) == normalize_for_lookup(toks[i][j + 1])}
    alt = build(exact) if exact else None

    if raw < SKIP_BELOW:                                   # far from every verse: no signal to decide with
        return list(shatrs), [], {**info, "decision": "undecided", "alternative": alt}

    dropped, best = set(), raw
    for c in cands[:MAX_CANDIDATES]:                       # greedy: keep a drop only if the score goes up
        s2 = score(build(dropped | {c}))
        if s2 > best:
            dropped, best = dropped | {c}, s2
    info["best_score"] = best
    if best < UNDECIDED_BELOW:
        return list(shatrs), [], {**info, "decision": "undecided", "alternative": alt}
    if not dropped:
        return list(shatrs), [], {**info, "decision": "kept"}      # a tie keeps what was said
    removed = [(i + 1, candidate_kind(toks[i][j], toks[i][j + 1]), toks[i][j], toks[i][j + 1])
               for i, j in sorted(dropped)]
    return build(dropped), removed, {**info, "decision": "collapsed"}

# ---------------------------------------------------------------- 2) LLM (stutter deletion + phonetic-only ASR correction)
SYSTEM = (
    "You clean up speech-recognition (Whisper ASR) text of Classical Arabic poetry (al-Fusha) recited aloud. "
    "You receive a JSON list of shatrs (half verses). Make ONLY strictly justified repairs in two cases:\n"
    "1) DELETE abandoned speech ONLY:\n"
    "- an immediate stuttered repetition;\n"
    "- an incomplete false-start fragment immediately followed by the intended word;\n"
    "- a broken self-correction the speaker immediately replaced.\n"
    "Keep deliberate poetic repetitions and valid distinct words (never drop the last word of Shatr 1 if it flows into Shatr 2).\n"
    "2) FIX phonetically similar ASR letter mistakes ONLY:\n"
    "- ASR often confuses close Arabic sounds: (ق/ك), (ط/ت), (ص/س), (ث/س), (ض/ظ/ذ/ز), (ح/ه), and hamza forms (أ/إ/آ/ا, ئ/ي, ؤ/و).\n"
    "- Replace a word ONLY IF it is clearly garbled, non-Fusha, or makes no sense in the verse AND a single phonetically very close Classical Arabic word restores the real meaning (example: كسورة -> قسورة in وليث قسورة).\n"
    "STRICT PROHIBITIONS:\n"
    "- NEVER change, simplify, or modernize valid Classical or rare/archaic Arabic words (such as حيدرة، ضرغام، آجام) just because they are uncommon.\n"
    "- NEVER add words, NEVER complete a verse from memory, NEVER paraphrase, NEVER reorder words, and NEVER add diacritics.\n"
    "- If uncertain whether a word is an ASR error or intentional rare Fusha, keep the original word untouched.\n"
    'Respond with valid JSON ONLY: {"shatrs": ["...", "..."]} matching the exact number of input items.'
)

PROVIDERS = {       # both speak the OpenAI "chat/completions" format, so one function serves both
    "groq":   {"url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY"},
}
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-3.5-flash-lite",
}


def _env_or_dotenv(var_name):
    val = os.environ.get(var_name, "").strip()
    if val:
        return val
    roots = [Path.cwd(), *Path(_HERE).resolve().parents[:4]]
    for root in roots:
        env_file = root / ".env"
        if not env_file.is_file():
            continue
        for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return ""


def _default_provider():
    explicit = os.environ.get("LLM_PROVIDER", "").strip()
    if explicit:
        return explicit
    if _env_or_dotenv("GROQ_API_KEY"):
        return "groq"
    if _env_or_dotenv("GEMINI_API_KEY"):
        return "gemini"
    return "groq"


LLM_PROVIDER = _default_provider()
LLM_MODEL = os.environ.get("LLM_MODEL", "")             # empty -> DEFAULT_MODELS[provider]
USER_AGENT = "bahr-meter/0.1"                           # some services block the default Python agent


def _key(provider):
    env = PROVIDERS[provider]["key_env"]
    key = _env_or_dotenv(env)
    if not key:
        raise RuntimeError(f"environment variable {env} is not set (checked env and .env)")
    return key


def _request(provider, path, body=None, timeout=30):
    cfg = PROVIDERS[provider]
    req = urllib.request.Request(
        cfg["url"] + path,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + _key(provider), "Content-Type": "application/json",
                 "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:                   # keep the service's own explanation (rate limit, bad model ...)
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None


def list_models(provider=None):
    """Print the model names your key can use, so you can pick LLM_MODEL."""
    provider = provider or LLM_PROVIDER
    for m in sorted(x["id"] for x in _request(provider, "/models")["data"]):
        print(m)


def make_caller(provider=None, model=None):
    """Returns call(system, user) -> answer text, for llm_cleanup(call=...)."""
    provider = provider or LLM_PROVIDER
    model = model or LLM_MODEL or DEFAULT_MODELS.get(provider)
    if not model:
        raise RuntimeError("no model chosen: set LLM_MODEL (run list_models() to see the names)")

    def call(system, user):
        data = _request(provider, "/chat/completions", {
            "model": model, "temperature": 0, "max_tokens": 2000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        })
        return data["choices"][0]["message"]["content"]
    return call


def call_llm(system, user):
    """Default backend used by llm_cleanup: provider and model come from LLM_PROVIDER / LLM_MODEL."""
    return make_caller()(system, user)


def _parse(answer, n):
    s = re.sub(r"^```(?:json)?|```$", "", answer.strip(), flags=re.M).strip()
    data = json.loads(s)
    out = data["shatrs"]
    if not isinstance(out, list) or len(out) != n or not all(isinstance(x, str) for x in out):
        raise ValueError("wrong shape")
    return out


def _phonetic_key(word):
    return normalize_for_lookup(word).translate(_PHONETIC_TRANS)


def is_phonetic_replacement(old_word, new_word):
    """True only if new_word is phonetically close to old_word (Whisper consonant/hamza slip)."""
    na = normalize_for_lookup(old_word)
    nb = normalize_for_lookup(new_word)
    if not na or not nb:
        return False
    if na == nb:
        return True
    pa, pb = _phonetic_key(old_word), _phonetic_key(new_word)
    if pa == pb and fuzz.ratio(na, nb) >= 50:
        return True
    if min(len(na), len(nb)) <= 3:
        return False
    return fuzz.ratio(pa, pb) >= PHONETIC_MIN_RATIO and fuzz.ratio(na, nb) >= RAW_MIN_RATIO


def _align_shatr(old_words, new_words):
    """Align new_words onto old_words without insertions or reordering.
    Allows <= LLM_MAX_DELETIONS dropped words and <= LLM_MAX_REPLACEMENTS phonetic swaps.
    Returns dict(words, deleted, replaced) or None if rejected."""
    m, n = len(old_words), len(new_words)
    if n == 0 or n > m:
        return None

    old_plain = [strip_diacritics(w) for w in old_words]
    new_plain = [strip_diacritics(w) for w in new_words]

    dp = {(0, 0): (0, 0, 0, 0, ())}
    for i in range(m + 1):
        for j in range(n + 1):
            state = dp.get((i, j))
            if state is None:
                continue
            cost, reps_c, n_del, n_rep, ops = state

            if i < m and n_del + 1 <= LLM_MAX_DELETIONS:
                nxt = (cost + 1, reps_c, n_del + 1, n_rep, ops + (("del", old_words[i]),))
                prev = dp.get((i + 1, j))
                if prev is None or nxt[:4] < prev[:4]:
                    dp[(i + 1, j)] = nxt

            if i < m and j < n:
                if old_plain[i] == new_plain[j]:
                    nxt = (cost, reps_c, n_del, n_rep, ops + (("keep", old_words[i]),))
                    prev = dp.get((i + 1, j + 1))
                    if prev is None or nxt[:4] < prev[:4]:
                        dp[(i + 1, j + 1)] = nxt
                elif n_rep + 1 <= LLM_MAX_REPLACEMENTS and is_phonetic_replacement(old_words[i], new_words[j]):
                    rep_w = new_plain[j] or new_words[j]
                    nxt = (cost + 1, reps_c + 1, n_del, n_rep + 1, ops + (("rep", old_words[i], rep_w),))
                    prev = dp.get((i + 1, j + 1))
                    if prev is None or nxt[:4] < prev[:4]:
                        dp[(i + 1, j + 1)] = nxt

    final = dp.get((m, n))
    if final is None:
        return None

    out_words, deleted, replaced = [], [], []
    for op in final[4]:
        if op[0] == "keep":
            out_words.append(op[1])
        elif op[0] == "rep":
            out_words.append(op[2])
            replaced.append((op[1], op[2]))
        else:
            deleted.append(op[1])
    if not out_words:
        return None
    return {"words": out_words, "deleted": deleted, "replaced": replaced}


def llm_cleanup(shatrs, call=call_llm):
    """shatrs: list of ASR shatr strings. Returns (cleaned_shatrs, info).
    Allows stutter deletions (<= LLM_MAX_DELETIONS) and phonetically close ASR word repairs
    (<= LLM_MAX_REPLACEMENTS, guarded by is_phonetic_replacement). Rejects additions, reordering,
    or unrelated word substitutions per shatr and keeps the original ASR words on rejection.
    info = {"used": bool, "error": str or None, "rejected": [index, ...],
            "deleted": [(index, [words])], "replaced": [(index, [(old_w, new_w), ...])]}"""
    info = {"used": False, "error": None, "rejected": [], "deleted": [], "replaced": []}
    try:
        answer = call(SYSTEM, json.dumps(shatrs, ensure_ascii=False))
        proposed = _parse(answer, len(shatrs))
    except Exception as e:                                   # no key, no network, bad JSON ... keep the ASR text
        info["error"] = f"{type(e).__name__}: {e}"
        return list(shatrs), info

    cleaned = []
    for i, (old, new) in enumerate(zip(shatrs, proposed)):
        old_words = old.split()
        aligned = _align_shatr(old_words, new.split())
        if aligned is None:
            cleaned.append(old)
            info["rejected"].append(i)
            continue
        cleaned.append(" ".join(aligned["words"]))
        if aligned["deleted"]:
            info["used"] = True
            info["deleted"].append((i, aligned["deleted"]))
        if aligned["replaced"]:
            info["used"] = True
            info["replaced"].append((i, aligned["replaced"]))
    return cleaned, info