"""
rules.py
--------
Step 2: character-diacritic clustering and dictionary application for a shatr.

The dictionary fills in diacritics for word stems we know reliably from the
training split. The final letter of each word (typically carrying inflection /
case endings) and any unknown positions are left open for the ML model.
"""

import re

import pandas as pd

# ------------------------------------------------------------------ Constants & Closed-Class Rules

# Arabic diacritic marks (tanween, fatha, damma, kasra, shadda, sukun, dagger alef)
TASHKEEL = re.compile(r"[\u064B-\u0652\u0670]")

# Sun letters cause definite-article lam assimilation and carry an initial shadda ('P').
SUN_LETTERS: frozenset[str] = frozenset("تثدذرزسشصضطظلن")

# Words whose leading "وال" or "كال" belongs to the root rather than prefix + definite article "ال".
FALSE_AL_PREFIXES: tuple[str, ...] = ("والد", "كالح")

# Common Arabic function words, particles, demonstratives, and relatives with
# deterministic diacritics matching the precomputed conventions in ml_rows.parquet.
CLOSED_CLASS_WORDS: dict[str, tuple[str, str]] = {
    "في": ("ف\u0650ي", "DU"),
    "على": ("ع\u064eل\u064eى", "DDU"),
    "ما": ("م\u064eا", "DU"),
    "يا": ("ي\u064eا", "DU"),
    "قد": ("ق\u064eد", "DU"),
    "لم": ("ل\u064eم\u0652", "DD"),
    "عن": ("ع\u064eن", "DU"),
    "لا": ("ل\u064eا", "DU"),
    "إلى": ("إ\u0650ل\u064eى", "DDU"),
    "أو": ("أ\u064eو", "DU"),
    "إذا": ("إ\u0650ذ\u064eا", "DDU"),
    "حتى": ("ح\u064eت\u0651\u064eى", "DDU"),
    "لو": ("ل\u064eو", "DU"),
    "الله": ("الل\u0651\u064eه", "DDDU"),
    "الذي": ("ال\u0651\u064eذ\u0650ي", "DDDU"),
    "التي": ("ال\u0651\u064eت\u0650ي", "DDDU"),
    "الذين": ("ال\u0651\u064eذ\u0650ين\u064e", "DDDDD"),
    "أنا": ("أ\u064eن\u064eا", "DDU"),
    "هذا": ("ه\u064eذ\u064eا", "DDU"),
    "هذه": ("ه\u064eذ\u0650ه", "DDU"),
    "ذلك": ("ذ\u064eل\u0650ك\u064e", "DDD"),
    "تلك": ("ت\u0650لك", "DUU"),
    "كم": ("ك\u064eم\u0652", "DD"),
    "هل": ("ه\u064eل\u0652", "DD"),
    "أنت": ("أ\u064eن\u0652ت", "DDU"),
    "كيف": ("ك\u064eي\u0652ف\u064e", "DDD"),
    "إلا": ("إ\u0650ل\u0651\u064eا", "DDU"),
    "إذ": ("إ\u0650ذ", "DU"),
    "أين": ("أ\u064eي\u0652ن\u064e", "DDD"),
    "لن": ("ل\u064eن\u0652", "DD"),
    "بل": ("ب\u064eل\u0652", "DD"),
    "نحن": ("ن\u064eح\u0652ن\u064f", "DDD"),
    "ليت": ("ل\u064eي\u0652ت\u064e", "DDD"),
    "لعل": ("ل\u064eع\u064eل\u0651\u064e", "DDD"),
    "ذو": ("ذ\u064fو", "DD"),
    "لكن": ("ل\u064eك\u0650ن", "DDU"),
    "متى": ("م\u064eت\u064eى", "DDU"),
    "ها": ("ه\u064eا", "DU"),
}

# Preposition "لِ" fused with relative pronouns drops the initial alef.
LI_RELATIVE_WORDS: dict[str, tuple[str, str]] = {
    "للذي": ("ل\u0650ل\u0651\u064eذ\u0650ي", "DDDU"),
    "للتي": ("ل\u0650ل\u0651\u064eت\u0650ي", "DDDU"),
    "للذين": ("ل\u0650ل\u0651\u064eذ\u0650ين\u064e", "DDDDD"),
}


# ------------------------------------------------------------------ Character Clustering & Stems


def clusters(word: str) -> list[list[str]]:
    """
    Group each base letter with its trailing diacritics.

    A diacritic is a separate code point in Python strings, whereas `state` has
    one entry per base letter. Grouping ensures both sequences have equal length.

    Example:
        "كِتَابٌ" -> [["ك", "ِ"], ["ت", "َ"], ["ا", ""], ["ب", "ٌ"]]

    Returns:
        List of [letter, diacritics] pairs (empty list for empty input).
    """
    out: list[list[str]] = []
    for ch in word:
        if TASHKEEL.match(ch) and out:
            out[-1][1] += ch          # attach the mark to the preceding base letter
        else:
            out.append([ch, ""])      # start a new base letter with no marks yet
    return out


def stem_of(word: str) -> str:
    """Return `word` without the diacritic marks on its final letter."""
    c = clusters(word)
    if not c:
        return ""
    return "".join(letter + marks for letter, marks in c[:-1]) + c[-1][0]


# ------------------------------------------------------------------ Dictionary Application


def apply_dictionary(
    text: str,
    known: str,
    state: str,
    dictionary: dict[str, str],
) -> tuple[str, str]:
    """
    Fill undecided stem letters in a shatr using the learned word dictionary.

    Args:
        text: Plain shatr without diacritics.
        known: Shatr containing only the marks already decided by deterministic rules.
        state: One character per character of `text`:
            - 'D' = decided (rules/dictionary are certain)
            - 'P' = partial (some marks known, more may be missing)
            - 'U' = unknown (the ML model predicts it)
        dictionary: Mapping `{plain_word: diacritized_stem}`.

    Returns:
        Tuple `(new_known, new_state)` with non-'D' stem letters filled from
        `dictionary` and promoted to state 'D'.

    Raises:
        ValueError: If `clusters(known)`, `text`, and `state` do not align in length.
    """
    kc = clusters(known)
    st = list(state)

    # All three representations must align character-for-character before editing.
    if not (len(kc) == len(text) == len(st)):
        raise ValueError(
            "Aligned lengths required for clusters(known), text, and state; "
            f"got len(clusters(known))={len(kc)}, len(text)={len(text)}, len(state)={len(st)}"
        )

    if not text:
        return known, state

    pos = 0  # index of the current word's first letter inside the shatr
    for word in text.split(" "):   # split(" ") preserves exact space offsets
        n = len(word)
        d = dictionary.get(word)

        if d:
            dc = clusters(d)

            # Only apply the dictionary entry when its base-letter count matches
            if len(dc) == n:
                for j in range(n - 1):          # leave the final letter open for the ML model
                    if st[pos + j] != "D":
                        kc[pos + j][1] = dc[j][1]
                        st[pos + j] = "D"

        pos += n + 1  # advance past the word and the single space separator

    new_known = "".join(letter + marks for letter, marks in kc)
    return new_known, "".join(st)


def apply_dictionary_df(df: pd.DataFrame, dictionary: dict[str, str]) -> pd.DataFrame:
    """
    Apply `apply_dictionary` across every row of a DataFrame.

    Args:
        df: DataFrame containing at least `"text"`, `"known"`, and `"state"` columns.
        dictionary: Mapping `{plain_word: diacritized_stem}`.

    Returns:
        A copy of `df` with updated `"known"` and `"state"` columns, leaving
        `"target"` and all other columns untouched.
    """
    updated = df.copy()
    if updated.empty:
        return updated

    results = [
        apply_dictionary(text, known, state, dictionary)
        for text, known, state in zip(updated["text"], updated["known"], updated["state"])
    ]
    updated["known"] = [k for k, _ in results]
    updated["state"] = [s for _, s in results]
    return updated


# ------------------------------------------------------------------ Deterministic Orthographic Rules


def apply_orthographic_rules(
    text: str,
    known: str | None = None,
    state: str | None = None,
) -> tuple[str, str]:
    """
    Apply deterministic Arabic orthographic and closed-class diacritic rules.

    Populates high-precision marks for common function words, definite articles
    (`ال` / `لل` and prefixed `و`/`ف`/`ب`/`ك` forms, including sun-letter shadda),
    and internal bare long alef (`ا`), while never overwriting existing `'D'` or
    user-supplied `'P'` positions.

    Args:
        text: Plain Arabic shatr without diacritics.
        known: Optional pre-initialized diacritized string aligned to `text`.
        state: Optional `'D'`/`'P'`/`'U'` state string aligned to `text`.

    Returns:
        Tuple `(new_known, new_state)` aligned character-for-character with `text`.

    Raises:
        ValueError: If only one of `known`/`state` is provided, or if lengths mismatch.
    """
    if (known is None) != (state is None):
        raise ValueError(
            "Both `known` and `state` must be provided together, or both omitted."
        )

    if known is None and state is None:
        kc = [[ch, ""] for ch in text]
        st = ["D" if ch.isspace() else "U" for ch in text]
    else:
        assert known is not None and state is not None
        kc = clusters(known)
        st = list(state)
        if not (len(kc) == len(text) == len(st)):
            raise ValueError(
                "Aligned lengths required for clusters(known), text, and state; "
                f"got len(clusters(known))={len(kc)}, len(text)={len(text)}, len(state)={len(st)}"
            )

    if not text:
        return "".join(ch + m for ch, m in kc), "".join(st)

    def _set_if_open(idx: int, mark: str, new_state: str) -> None:
        if st[idx] == "U":
            kc[idx][1] = mark
            st[idx] = new_state

    def _apply_template(start: int, word_known: str, word_state: str) -> None:
        for j, ((_, mark), s_flag) in enumerate(zip(clusters(word_known), word_state)):
            if s_flag != "U":
                _set_if_open(start + j, mark, s_flag)

    pos = 0
    for word in text.split(" "):
        n = len(word)
        if n > 0:
            # 1) Closed-class function words and prefixed variants take precedence.
            if word in CLOSED_CLASS_WORDS:
                _apply_template(pos, *CLOSED_CLASS_WORDS[word])
            elif word in LI_RELATIVE_WORDS:
                _apply_template(pos, *LI_RELATIVE_WORDS[word])
            elif n >= 3 and word[0] in ("و", "ف") and word[1:] in CLOSED_CLASS_WORDS:
                _set_if_open(pos, "\u064e", "D")
                _apply_template(pos + 1, *CLOSED_CLASS_WORDS[word[1:]])
            elif (
                n >= 4
                and word[0] in ("ب", "ك")
                and word[1:] in ("الذي", "التي", "الذين")
            ):
                _set_if_open(pos, "\u0650" if word[0] == "ب" else "\u064e", "D")
                _apply_template(pos + 1, *CLOSED_CLASS_WORDS[word[1:]])
            else:
                # 2) Definite article (ال / لل) and attached conjunction/preposition prefixes.
                if not word.startswith(FALSE_AL_PREFIXES):
                    if n >= 6 and word[0] in ("و", "ف") and word[1:4] == "بال":
                        _set_if_open(pos, "\u064e", "D")
                        _set_if_open(pos + 1, "\u0650", "D")
                        _set_if_open(pos + 2, "", "D")
                        if word[4] in SUN_LETTERS:
                            _set_if_open(pos + 3, "", "D")
                            _set_if_open(pos + 4, "\u0651", "P")
                        else:
                            _set_if_open(pos + 3, "\u0652", "D")
                    elif n >= 5 and word[0] in ("و", "ف") and word[1:3] == "لل":
                        _set_if_open(pos, "\u064e", "D")
                        _set_if_open(pos + 1, "\u0650", "D")
                        if word[3] in SUN_LETTERS:
                            _set_if_open(pos + 3, "\u0651", "P")
                    elif (
                        n >= 5
                        and word[0] in ("و", "ف", "ب", "ك")
                        and word[1:3] == "ال"
                    ):
                        _set_if_open(pos, "\u0650" if word[0] == "ب" else "\u064e", "D")
                        _set_if_open(pos + 1, "", "D")
                        if word[3] in SUN_LETTERS:
                            _set_if_open(pos + 2, "", "D")
                            _set_if_open(pos + 3, "\u0651", "P")
                        else:
                            _set_if_open(pos + 2, "\u0652", "D")
                    elif n >= 4 and word[:2] == "ال":
                        _set_if_open(pos, "", "D")
                        if word[2] in SUN_LETTERS:
                            _set_if_open(pos + 1, "", "D")
                            _set_if_open(pos + 2, "\u0651", "P")
                        else:
                            _set_if_open(pos + 1, "\u0652", "D")
                    elif n >= 4 and word[:2] == "لل":
                        _set_if_open(pos, "\u0650", "D")
                        if word[2] in SUN_LETTERS:
                            _set_if_open(pos + 2, "\u0651", "P")

                # 3) Internal bare long alef ('ا') is vowelless and usually preceded by fatha ('P').
                for j in range(1, n - 1):
                    if word[j] == "ا" and st[pos + j] == "U":
                        prev = word[j - 1]
                        if prev in ("و", "ا") or (j == 1 and prev in ("ب", "ل")):
                            continue
                        _set_if_open(pos + j, "", "D")
                        _set_if_open(pos + j - 1, "\u064e", "P")

        pos += n + 1

    return "".join(ch + mark for ch, mark in kc), "".join(st)
