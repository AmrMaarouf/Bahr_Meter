"""
cleanup.py -- fix what a reciter's stutter / false start does to the ASR text.

    pip install rapidfuzz                  (the LLM call uses only the standard library)
"""
import json
import os
import re
import urllib.error
import urllib.request

from rapidfuzz import fuzz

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

# ---------------------------------------------------------------- 2) LLM (deletion only)
SYSTEM = (
    "You clean up speech-recognition text of Classical Arabic poetry (al-Fusha) recited by a person who may "
    "stutter, hesitate, or correct themselves. You get a JSON list of shatrs (half verses). Your job has two parts:\n"
    "1) DELETE words that the speaker abandoned:\n"
    "- a word that is repeated right away (a stutter);\n"
    "- a false start: a fragment that the next word completes;\n"
    "- a wrong word that the speaker immediately replaced with the word they meant.\n"
    "Delete a repetition only when it looks like a stutter; keep one that looks deliberate in the poetry "
    "(for example a repeated call).\n"
    "2) CHECK each remaining word to make sure it is valid Classical Arabic (al-Fusha). If a word is not valid "
    "al-Fusha (for example a dialect word, non-Arabic word, or garbled ASR spelling), replace ONLY that word "
    "with the closest valid al-Fusha word that fits the sound and context.\n"
    "Rules:" 
    "do not delete a word at the end of Shatr 1 if it is grammatically part of Shatr 2 or if both words are distinct valid words in the verse (only delete clear stutters or true abandoned self-corrections).\n"
    "never add extra words, never reorder words, never complete a shatr, never replace the verse with a "
    "poem you know, never add diacritics, and never change a word that is already valid al-Fusha. If you are "
    "not sure, keep the word as given. "
    'Answer with JSON only, no other text: {"shatrs": ["...", "..."]} with the same number of items.'
)



PROVIDERS = {       # both speak the OpenAI "chat/completions" format, so one function serves both
    "groq":   {"url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY"},
}
DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b"}        # the model tested; models get retired, check list_models()
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")
LLM_MODEL = os.environ.get("LLM_MODEL", "")             # empty -> DEFAULT_MODELS[provider]
USER_AGENT = "bahr-meter/0.1"                           # some services block the default Python agent


def _key(provider):
    env = PROVIDERS[provider]["key_env"]
    key = os.environ.get(env)
    if not key:
        raise RuntimeError(f"environment variable {env} is not set")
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


def _keep_indices(old_words, new_words):
    """Positions in old_words that new_words keeps, in order. None if new_words is NOT a subsequence of
    old_words (the LLM changed, added or reordered a word)."""
    keys = [strip_diacritics(w) for w in old_words]
    kept, j = [], 0
    for w in new_words:
        k = strip_diacritics(w)
        while j < len(keys) and keys[j] != k:
            j += 1
        if j == len(keys):
            return None
        kept.append(j)
        j += 1
    return kept


def llm_cleanup(shatrs, call=call_llm):
    """shatrs: list of ASR shatr strings. Returns (cleaned_shatrs, info). Deletion only.
    A shatr keeps its ASR text if the LLM changed or added a word, deleted more than LLM_MAX_DELETIONS
    words, or deleted everything. The output words are always the ORIGINAL ASR words.
    info = {"used": bool, "error": str or None, "rejected": [index, ...], "deleted": [(index, [words])]}"""
    info = {"used": False, "error": None, "rejected": [], "deleted": []}
    try:
        answer = call(SYSTEM, json.dumps(shatrs, ensure_ascii=False))
        proposed = _parse(answer, len(shatrs))
    except Exception as e:                                   # no key, no network, bad JSON ... keep the ASR text
        info["error"] = f"{type(e).__name__}: {e}"
        return list(shatrs), info

    cleaned = []
    for i, (old, new) in enumerate(zip(shatrs, proposed)):
        old_words = old.split()
        kept = _keep_indices(old_words, new.split())
        if kept is None or not kept or len(old_words) - len(kept) > LLM_MAX_DELETIONS:
            cleaned.append(old)
            info["rejected"].append(i)
            continue
        cleaned.append(" ".join(old_words[j] for j in kept))
        gone = [w for j, w in enumerate(old_words) if j not in set(kept)]
        if gone:
            info["used"] = True
            info["deleted"].append((i, gone))
    return cleaned, info