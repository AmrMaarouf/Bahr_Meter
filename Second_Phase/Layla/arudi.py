"""Convert a fully diacritized shatr into arudi writing (what is pronounced is what is written).

The rules, in the order to_arudi applies them:
  0. clean / fill_implicit: tidy the text (ٱ -> ا, no tatweel or punctuation) and add
     the marks that are certain but missing (عَلى -> عَلَى، حَتّى -> حَتَّى).
  1. expand_word: shadda, tanween, madda, ta marbuta, alef maqsura, dagger alef,
     hidden long vowels (هذا), silent letters (عمرو، أولئك، مائة), silent alef (كتبوا).
  2. Ishba' inside the shatr: pronoun ha (له -> لهو) and plural mim (عليكمُ -> عليكمو).
  3. handle_article: silent wasl alef after a prefix, silent sun lam (الشَّمْس، وَالشَّمْس).
  4. Hamzat al-wasl: pronounced at the start (fix_start_wasl), dropped elsewhere, where
     the two sakins that meet are resolved (connect_wasl).
  5. lengthen_end: ishba' of the last vowel of the shatr.
"""

import re
from dataclasses import dataclass

try:
    from .rules import clusters, TASHKEEL
except ImportError:
    from rules import clusters, TASHKEEL

# ------------------------------------------------------------------ Constants & Lookup Tables

FATHA, DAMMA, KASRA = "\u064E", "\u064F", "\u0650"
SHADDA, SUKUN, DAGGER = "\u0651", "\u0652", "\u0670"
TANWEEN = {"\u064B": FATHA, "\u064C": DAMMA, "\u064D": KASRA}   # tanween mark -> short vowel
VOWELS = {FATHA, DAMMA, KASRA}
MADD = {"ا": FATHA, "و": DAMMA, "ي": KASRA}                     # long-vowel letter -> vowel before it
ISHBA = {vowel: letter for letter, vowel in MADD.items()}       # vowel -> its long-vowel letter
IMPLIED = {**MADD, "ى": FATHA}                                  # bare long-vowel letter -> vowel before it

SUN_LETTERS = set("تثدذرزسشصضطظلن")
PREFIX_VOWEL = {"و": FATHA, "ف": FATHA, "ك": FATHA, "ب": KASRA, "ل": KASRA, "أ": FATHA}  # one-letter prefixes
LOOKUP_PREFIXES = set(PREFIX_VOWEL) | {"ت"}        # also for dictionary lookups: تالله
WASL_DOUBLED = set("تثدذزصضطظ")   # wasl verbs with a shadda after the alef: وَاتَّقُوا، فَادَّكَرَ
WASL_NOUNS = ("ابن", "ابنة", "ابنت", "اسم", "اثن", "امرؤ", "امرأ", "امرئ")  # always إِ at the start
RELATIVE = ("ذي", "تي", "ذين")    # الذي، التي، الذين: one written lam that carries a shadda
PRONOUN_SUFFIXES = ("ي", "ني", "ك", "ه", "ها", "نا", "هم", "هن", "كم", "كن", "هما", "كما")

# Words with a pronounced long vowel that is not written.
# Value = (index of the letter after which it is inserted, letter to insert).
# Also found with a prefix, the article and a pronoun suffix (والله، الإله، إلهي، لكنها).
HIDDEN_MADD = {
    # Found in the sources
    "هذا": (0, "ا"), "هذه": (0, "ا"), "هذان": (0, "ا"), "هؤلاء": (0, "ا"),
    "ذلك": (0, "ا"), "لكن": (0, "ا"), "الله": (2, "ا"),
    "داود": (2, "و"), "طاوس": (2, "و"),
    # From general knowledge (NOT found in the sources, verify later)
    "هذي": (0, "ا"), "هذين": (0, "ا"), "هكذا": (0, "ا"), "ذلكم": (0, "ا"), "ذلكن": (0, "ا"),
    "كذلك": (1, "ا"), "ولكن": (1, "ا"), "رحمن": (2, "ا"), "إله": (1, "ا"),
    "لله": (1, "ا"),      # لِلَّهِ: the article is merged into the prefix lam
    "اللهم": (2, "ا"), "لكنما": (0, "ا"), "ذلكما": (0, "ا"), "سموات": (1, "ا"),
    "أولئك": (2, "ا"),    # أُولَئِكَ -> أُلَائِكَ (its waw is in SILENT)
}
# Words with a letter that is written but not pronounced.
# Value = index of the silent letter.
SILENT = {
    "عمرو": 3,
    "أولئك": 1, "أولو": 1, "أولي": 1, "أولات": 1,
    "مائة": 1, "مائتان": 1, "مائتين": 1,
}
# Words ending in a root ha (not a pronoun) after a vowel: never lengthened.
# Matched as whole words (prefixes and the article allowed). Extend when needed.
ROOT_HA = dict.fromkeys((
    "فواكه", "شبه", "يشبه", "تشبه", "أشبه", "شابه", "تشابه", "اشتبه",
    "نبه", "ينبه", "تنبه", "انتبه", "فقه", "يفقه", "تفقه", "تافه", "سفه",
    "يكره", "تكره", "أكره", "نكره", "توجه", "يتوجه", "اتجه", "يتجه", "تنزه", "ينزه",
))


# ------------------------------------------------------------------ Data Model

@dataclass
class Sym:
    """One pronounced letter: its vowel ('' = none), whether it has a sukun,
    and whether it is the noon of a tanween."""
    letter: str
    vowel: str = ""
    sukun: bool = False
    tanween: bool = False


# ---------------------------------------------------------------- 0. text clean-up

def clean(shatr: str | None) -> str:
    """Keep only Arabic letters, diacritics and spaces (ٱ -> ا, no tatweel or punctuation)."""
    if not shatr:
        return ""
    shatr = shatr.replace("ٱ", "ا").replace("ی", "ي").replace("ک", "ك")
    shatr = re.sub(r"[^\u0621-\u063A\u0641-\u064A\u064B-\u0652\u0670\s]", "", shatr)
    return re.sub(r"(^|\s)[\u064B-\u0652\u0670]+", r"\1", shatr)   # no mark without a letter


def implied_vowel(cl, i):
    """The vowel letter i must have, judged by the letter after it (fatha if unknown)."""
    nxt = cl[i + 1] if i + 1 < len(cl) else None
    return IMPLIED[nxt[0]] if nxt and not nxt[1] and nxt[0] in IMPLIED else FATHA


def fill_implicit(cl, last_word):
    """Add the marks that are certain but missing, and fix impossible ones (in place).

    Fully diacritized text is not changed, except for these impossible cases:
    1. ى after a kasra is a ya (Egyptian spelling: فِى -> فِي).
    2. A long-vowel letter carrying the vowel before it is just a long vowel (فِيِ -> فِي).
    3. A shadda without a vowel takes the vowel the next letter implies (حَتّى -> حَتَّى).
       On the last letter of the shatr it is a pause: one sakin letter (أَجَلّ -> أَجَلْ).
    4. A bare letter before a bare long-vowel letter takes its vowel (عَلى -> عَلَى، في -> فِي).
       Rules 3-4 go right to left, so سوار gets سِوَار, not سُوار.
    5. The first letter of a word always has a vowel (except the wasl alef).
    """
    for i in range(1, len(cl)):
        prev_marks, (ch, marks) = cl[i - 1][1], cl[i]
        if ch == "ى" and KASRA in prev_marks:
            cl[i][0] = "ي"                                       # 1
        if ch == "ا" and FATHA in marks:
            if not any(m in VOWELS or m in TANWEEN for m in prev_marks):
                cl[i - 1][1] += FATHA                            # misplaced fatha on alef (لاَ -> لَا)
            cl[i][1] = marks.replace(FATHA, "")
        if cl[i][0] in "وي" and marks == MADD[cl[i][0]] and MADD[cl[i][0]] in prev_marks:
            cl[i][1] = ""                                        # 2
    for i in range(len(cl) - 1, -1, -1):
        ch, marks = cl[i]
        has_vowel = any(m in VOWELS or m in TANWEEN for m in marks)
        if SHADDA in marks and not has_vowel:                    # 3
            if i == len(cl) - 1 and last_word:
                cl[i][1] = SUKUN
            else:
                cl[i][1] += implied_vowel(cl, i)
        elif not marks and ch not in "اىآ" and i + 1 < len(cl) and not cl[i + 1][1] \
                and cl[i + 1][0] in IMPLIED \
                and not (ch == "و" and cl[i + 1][0] == "ا" and i + 2 == len(cl)):  # كتبوا
            cl[i][1] = implied_vowel(cl, i)                      # 4
    if cl and not cl[0][1] and cl[0][0] not in "اآ":
        cl[0][1] = KASRA if cl[0][0] == "إ" else implied_vowel(cl, 0)   # 5


# ---------------------------------------------------------------- 1. inside a word

def lookup(table, stripped, extended=False):
    """Find a word of `table` in `stripped`, allowing up to two prefix letters (والله، فبهذا، أهذا).

    extended: also allow the article (الإله، للإله) and a pronoun suffix (إلهي، لكنها).
    Returns (index of the word's first letter in `stripped`, value) or None.
    """
    articles = ("", "ال", "ل") if extended else ("",)
    suffixes = ("",) + PRONOUN_SUFFIXES if extended else ("",)
    for k in range(3):
        head = stripped[:k]
        if not all(c in LOOKUP_PREFIXES for c in head):
            continue
        for article in articles:
            if not stripped.startswith(article, k) or (article == "ل" and not head.endswith("ل")):
                continue
            start = k + len(article)
            for suffix in suffixes:
                word = stripped[start:len(stripped) - len(suffix)]
                if stripped.endswith(suffix) and word in table:
                    return start, table[word]
    return None


def expand_word(word, last=False):
    """Turn one diacritized word into a list of Sym, applying the word-internal rules.

    last: the word ends the shatr (a final shadda without a vowel is then a pause).
    """
    cl = clusters(word)
    fill_implicit(cl, last)
    stripped = TASHKEEL.sub("", word)

    hidden = silent = None
    found = lookup(HIDDEN_MADD, stripped, extended=True)
    if found:
        start, (index, letter) = found
        hidden = (index + start, letter)
    found = lookup(SILENT, stripped)
    if found:
        start, index = found
        silent = index + start

    out, i = [], 0
    while i < len(cl):
        if i == silent:                     # written but not pronounced (عمرو، أولئك، مائة)
            i += 1
            continue
        ch, marks = cl[i]
        vowel = next((m for m in marks if m in VOWELS), "")
        tan = next((m for m in marks if m in TANWEEN), "")

        if ch == "آ":                       # madda = hamza + long alef
            out += [Sym("أ", FATHA), Sym("ا")]
            i += 1
            continue
        if ch in "اى" and tan and out:      # tanween on the final alef: move it to the letter before
            out[-1].vowel, out[-1].sukun = FATHA, False
            out.append(Sym("ن", sukun=True, tanween=True))
            i += 1
            continue
        if ch == "ة":                       # ta marbuta: "t" if it has a vowel, "h" at a pause
            ch = "ت" if (vowel or tan) else "ه"
        if ch == "ى":                       # alef maqsura is pronounced as alef
            ch = "ا"

        v = vowel or (TANWEEN[tan] if tan else "")
        if SHADDA in marks:                 # shadda = the letter twice: sukun first, then the vowel
            out += [Sym(ch, sukun=True), Sym(ch, v)]
        else:
            out.append(Sym(ch, v, SUKUN in marks))

        if DAGGER in marks and ch != "ا":   # dagger alef is a long alef (but عَلَىٰ has one already)
            out.append(Sym("ا"))
        if tan:                             # tanween = vowel + noon with sukun
            out.append(Sym("ن", sukun=True, tanween=True))
            nxt = cl[i + 1] if i + 1 < len(cl) else None
            if tan == "\u064B" and nxt and nxt[0] in "اى" and not nxt[1]:
                i += 1                      # the silent alef written after fathatan
        if hidden and i == hidden[0] and DAGGER not in marks:
            out[-1].vowel, out[-1].sukun = MADD[hidden[1]], False
            out.append(Sym(hidden[1]))      # pronounced long vowel that is not written
        i += 1

    # Silent alef after waw al-jama'a (كتبوا -> كتبو)
    if len(out) >= 3 and out[-1].letter == "ا" and not out[-1].vowel \
            and out[-2].letter == "و" and not out[-2].vowel:
        out.pop()
    return out


# ---------------------------------------------------------------- 2. ishba' inside the shatr

def lengthen_pronoun_ha(words, stripped):
    """Lengthen a word-final ha (damma/kasra) when the letter before it has a vowel (له -> لهو)."""
    for i, w in enumerate(words[:-1]):      # the last word is handled by lengthen_end
        if len(w) < 2:
            continue
        ha = w[-1]
        if ha.letter != "ه" or ha.vowel not in (DAMMA, KASRA):
            continue
        if not w[-2].vowel:                 # after a sukun or a long vowel: no lengthening (عنه، فيه)
            continue
        if lookup(ROOT_HA, stripped[i], extended=True):   # root ha, not a pronoun (الفواكه، يشبه)
            continue
        nxt = words[i + 1]
        if nxt and nxt[0].letter == "ا" and len(nxt) > 1:   # a wasl alef follows: a sukun comes next
            continue
        w.append(Sym(ISHBA[ha.vowel]))


def is_mim_jam(w):
    """Plural pronoun mim: كُم، تُم، هُم، هِم (عليكم، أنتم، عليهم)."""
    if len(w) < 2 or w[-1].letter != "م":
        return False
    before = w[-2]
    return before.letter in "كته" and (
        before.vowel == DAMMA or (before.letter == "ه" and before.vowel == KASRA))


def lengthen_mim_jam(words):
    """Lengthen a plural mim that has a damma (عليكمُ -> عليكمو), unless a wasl alef follows."""
    for i, w in enumerate(words[:-1]):      # the last word is handled by lengthen_end
        if not is_mim_jam(w) or w[-1].vowel != DAMMA:
            continue
        nxt = words[i + 1]
        if nxt and nxt[0].letter == "ا" and len(nxt) > 1:
            continue
        w.append(Sym("و"))


# ---------------------------------------------------------------- 3. the article and prefixes

def is_wasl_alef(word, k):
    """True if word[k] is a hamzat wasl coming after the prefix letters word[:k].

    Yes: وَالْقَمَر، بِالشَّمْس، فَاسْتَمِعْ، وَاِذْكُرِي، وَاتَّقُوا.
    No (a long alef of the word itself): فَالِق، كَافَّة، بَالِغ.
    """
    if k < 0 or k + 2 >= len(word):
        return False
    if not all(PREFIX_VOWEL.get(s.letter) == s.vowel for s in word[:k]):
        # Allow تَ (ta' al-qasam) only before 'اللـ' (تَاللَّهِ)
        if not (k == 1 and word[0].letter == "ت" and word[0].vowel == FATHA
                and word[1].letter == "ا" and word[2].letter == "ل" and not word[2].vowel):
            return False                              # بَ is not the prefix بِ (بَالِغ)
    alef, nxt, after = word[k], word[k + 1], word[k + 2]
    if alef.letter != "ا":
        return False
    if alef.vowel:                                    # اِ، اُ: a long alef never carries a vowel
        return True
    if nxt.letter == "ل" and not nxt.vowel:           # the article
        return True
    doubled = nxt.sukun and after.letter == nxt.letter
    return nxt.sukun and (not doubled or nxt.letter in WASL_DOUBLED)


def handle_article(word):
    """Apply the 'ال' rules at the start of a word, with or without a prefix.

    1. After a prefix (وَالْ، بِالْ، فَاسْـ) the wasl alef is silent, so it is dropped.
    2. Before a sun letter the lam is silent (الشَّمْسُ -> اشْشَمْسُ). Without the shadda
       (الشَمْسُ) the lam becomes the sun letter. الذي، التي، الذين keep a double lam.
    """
    if not word:
        return
    # Index of the article lam: 1 for 'ال' or 'لل', 2 for 'ولل' / 'فلل'
    if word[0].letter == "ا" or (word[0].letter == "ل" and word[0].vowel):
        lam = 1
    elif len(word) > 2 and word[0].letter in "وف" and word[0].vowel == FATHA \
            and word[1].letter == "ل" and word[1].vowel:
        lam = 2
    else:
        lam = None
    for k in (1, 2):                                  # one or two prefix letters
        if len(word) > k + 2 and is_wasl_alef(word, k):
            is_article = word[k + 1].letter == "ل" and not word[k + 1].vowel
            del word[k]                               # alef after a prefix is not pronounced
            lam = k if is_article else None
            break
    if lam is None or len(word) <= lam + 2 or word[lam].letter != "ل" or word[lam].vowel:
        return
    nxt = word[lam + 1]
    if nxt.sukun and word[lam + 2].letter == nxt.letter:
        del word[lam]                                 # sun letter with shadda: the lam is silent
    elif nxt.letter in SUN_LETTERS and not nxt.sukun:   # shadda missing on sun letter
        if "".join(s.letter for s in word[lam + 1:]) in RELATIVE:
            word[lam].sukun = True                    # الذي / الْذِي -> الْلَذي
            word.insert(lam + 1, Sym("ل", FATHA))
        else:
            word[lam] = Sym(nxt.letter, sukun=True)   # الشَمْس / الْشَمْس -> اشْشَمْس
    else:
        word[lam].sukun = True                        # lunar lam is always sakin (الأَرْض -> أَلْأَرْض)


# ---------------------------------------------------------------- 4. hamzat al-wasl

def is_article_start(word):
    """True if the word starts with the article 'ال' (checked before handle_article)."""
    return len(word) > 2 and word[0].letter == "ا" and word[1].letter == "ل" and not word[1].vowel


def fix_start_wasl(word, article, plain):
    """At the start of the shatr the hamzat wasl is pronounced: write it as أَ، أُ or إِ.

    أَ for the article, أُ for a verb whose third letter has a damma (اُكْتُبْ، اُسْتُشْهِدَ),
    إِ otherwise (and always for ابن، اسم، امرؤ...). A vowel written on the alef wins.
    plain: the word without diacritics.
    """
    if len(word) < 2 or word[0].letter != "ا" or (word[1].vowel and not word[0].vowel):
        return
    if word[0].vowel:
        vowel = word[0].vowel
    elif article:
        vowel = FATHA
    elif len(word) > 2 and word[2].vowel == DAMMA \
            and plain != "است" and not plain.startswith(WASL_NOUNS):
        vowel = DAMMA
    else:
        vowel = KASRA
    word[0] = Sym("إ" if vowel == KASRA else "أ", vowel)


def connect_wasl(prev, word, prev_plain):
    """Drop the hamzat wasl of `word` and join it to the end of the previous word.

    The two sakins that meet are resolved:
    - a long vowel is shortened (فِي الْبَيْتِ -> فِلْبَيْتِ),
    - otherwise the sakin gets a vowel: damma for the plural mim, مُذْ and a waw al-jama'a
      after a fatha (اشْتَرَوُا الضَّلَالَةَ), fatha for مِنْ, kasra for everything else.
    prev_plain: the previous word without diacritics.
    """
    if not prev or not word:
        return
    last = prev[-1]
    if len(prev) >= 2 and last.letter in MADD and not last.vowel \
            and prev[-2].vowel == MADD[last.letter]:
        prev.pop()                                  # long vowel is shortened: في الـ -> فِلْ
    elif not last.vowel:
        if is_mim_jam(prev) or prev_plain == "مذ" or (
                len(prev) >= 2 and last.letter == "و"
                and prev_plain.endswith("وا") and prev[-2].vowel == FATHA):
            last.vowel = DAMMA                      # عليكمُ الـ، مُذُ الـ، رَأَوُا الـ
        elif len(prev) >= 2 and prev_plain in ("من", "ومن", "فمن") and prev[-2].vowel == KASRA:
            last.vowel = FATHA                      # مِنَ الـ (but مَنِ الـ)
        else:
            last.vowel = KASRA                      # other closed endings get a kasra
        last.sukun = False
    del word[0]


# ---------------------------------------------------------------- 5. end of the shatr

def lengthen_end(words):
    """Lengthen the vowel of the last letter of the shatr (damma -> و, fatha -> ا, kasra -> ي).

    A tanween at the end loses its noon first (منزلٍ -> منزلي، سلامًا -> سلاما).
    """
    if not words or not words[-1]:
        return
    w = words[-1]
    if len(w) > 1 and w[-1].tanween:
        w.pop()
    if w and w[-1].vowel in ISHBA:
        w.append(Sym(ISHBA[w[-1].vowel]))


# ---------------------------------------------------------------- 6. main entrypoint

def _render_word(w: list[Sym]) -> str:
    """Render a single expanded word symbol list back into diacritized arudi text."""
    return "".join(s.letter + (s.vowel or (SUKUN if s.sukun else "")) for s in w)


def render(words: list[list[Sym]]) -> str:
    """Write the symbols back as text: letter + vowel (or sukun)."""
    return " ".join(_render_word(w) for w in words)


def shorten_ana(words: list[list[Sym]], stripped: list[str]) -> None:
    """Drop the silent final alef of أنا mid-shatr (أَنَا -> أَنَ), unless it ends the shatr."""
    for w, plain in zip(words[:-1], stripped[:-1]):
        if w and plain in ("أنا", "وأنا", "فأنا") and w[-1].letter == "ا" and not w[-1].vowel:
            w.pop()


def _to_arudi_word_syms(
    shatr: str | None,
    ha: bool = True,
    mim: bool = True,
    end: bool = True,
    ana: bool = False,
) -> tuple[list[str], list[list[Sym]]]:
    """Compute raw surface words paired with their transformed arudi Sym lists."""
    if not shatr:
        return [], []
    raw = clean(shatr).split()
    if not raw:
        return [], []
    words = [expand_word(w, last=(i == len(raw) - 1)) for i, w in enumerate(raw)]
    stripped = [TASHKEEL.sub("", w) for w in raw]
    article = is_article_start(words[0])            # check before the lam can be dropped
    if ana:
        shorten_ana(words, stripped)
    if ha:
        lengthen_pronoun_ha(words, stripped)
    if mim:
        lengthen_mim_jam(words)
    for w in words:
        handle_article(w)
    fix_start_wasl(words[0], article, stripped[0])
    for i in range(1, len(words)):
        w = words[i]
        if len(w) > 1 and w[0].letter == "ا":       # plain alef at the start = hamzat wasl
            connect_wasl(words[i - 1], w, stripped[i - 1])
    if end:
        lengthen_end(words)
    return [TASHKEEL.sub("", w) for w in raw], words


def to_arudi(
    shatr: str | None,
    ha: bool = True,
    mim: bool = True,
    end: bool = True,
    ana: bool = False,
) -> str:
    """Return the arudi writing of a fully diacritized shatr.

    ha:  lengthen the pronoun ha inside the shatr.
    mim: lengthen the plural mim (with a damma) inside the shatr.
    end: lengthen the final vowel of the shatr.
    ana: drop the final alef of أنا inside the shatr (أَنَا -> أَنَ).
    All are switches so we can test them against the meter later.
    """
    _, words = _to_arudi_word_syms(shatr, ha=ha, mim=mim, end=end, ana=ana)
    return render(words) if words else ""


def to_arudi_words(
    shatr: str | None,
    ha: bool = True,
    mim: bool = True,
    end: bool = True,
    ana: bool = False,
) -> list[tuple[str, str]]:
    """Return `(plain_word, arudi_word)` pairs preserving exact word alignment."""
    plain_words, words = _to_arudi_word_syms(shatr, ha=ha, mim=mim, end=end, ana=ana)
    return [(pw, _render_word(w)) for pw, w in zip(plain_words, words)]
