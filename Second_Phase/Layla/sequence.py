"""
sequence.py
-----------
Step 5: Convert arudi phonetic writing into a binary 1/0 prosodic sequence
(`1` = moving/voweled letter, `0` = silent/sakin letter) and check validity.
"""

try:
    from .arudi import to_arudi, to_arudi_words, VOWELS
    from .rules import clusters
except ImportError:
    from arudi import to_arudi, to_arudi_words, VOWELS
    from rules import clusters

# ------------------------------------------------------------------ Constants

# Arabic letters only (including alef wasla U+0671): no spaces, punctuation, digits, or tatweel.
LETTERS = (set(map(chr, range(0x0621, 0x064B))) - {"\u0640"}) | {"\u0671"}


# ------------------------------------------------------------------ Prosodic Sequence & Checks


def to_sequence(arudi_text: str | None, force_start: bool = True) -> str:
    """
    Return the 1/0 prosodic string of an arudi-written text.

    A letter carrying a short vowel maps to '1'. A letter with a sukun or no mark
    (long-vowel letters and letters inserted by ishba') maps to '0'.

    Args:
        arudi_text: Arudi-written Arabic text (or None/empty).
        force_start: If True, force the first prosodic symbol to '1' because an
            Arabic shatr cannot begin with a silent letter.

    Returns:
        Binary string of '1' and '0' characters, or "" for empty/None input.
    """
    if not arudi_text:
        return ""

    seq: list[str] = []
    for letter, marks in clusters(arudi_text):
        if letter not in LETTERS:          # skip spaces and any non-letter characters
            continue
        seq.append("1" if any(m in VOWELS for m in marks) else "0")
    if force_start and seq:
        seq[0] = "1"
    return "".join(seq)


def shatr_to_sequence(shatr: str | None, force_start: bool = True, **kwargs) -> str:
    """
    Full prosodic chain for one diacritized shatr: convert to arudi writing, then 1/0 string.

    Args:
        shatr: Diacritized Arabic shatr (or None/empty).
        force_start: Forwarded to `to_sequence` to enforce an initial moving letter.
        **kwargs: Optional prosodic switches (`ha`, `mim`, `end`, `ana`) forwarded to `to_arudi`.

    Returns:
        Binary prosodic sequence string, or "" for empty/None input.
    """
    if not shatr:
        return ""
    return to_sequence(to_arudi(shatr, **kwargs), force_start=force_start)


def shatr_to_word_bits(
    shatr: str | None,
    force_start: bool = True,
    **kwargs,
) -> list[tuple[str, str]]:
    """Return `[(plain_word, bits), ...]` aligned with `shatr_to_sequence`."""
    if not shatr:
        return []
    pairs = to_arudi_words(shatr, **kwargs)
    return [
        (word, to_sequence(arudi_w, force_start=(force_start and i == 0)))
        for i, (word, arudi_w) in enumerate(pairs)
    ]


def problems(seq: str) -> list[str]:
    """Return reasons why a 1/0 sequence looks prosodically invalid (empty list = valid)."""
    issues: list[str] = []
    if not seq:
        issues.append("empty")
    if "000" in seq:
        issues.append("three silent letters in a row")
    return issues
