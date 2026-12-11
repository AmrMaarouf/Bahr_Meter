"""
rules.py  --  rule-based diacritization

prepare_shatr(text) takes a plain shatr and returns, per character:
    letters : the base character (spaces are kept as their own entries)
    marks   : the diacritic(s) known for it ("" = none known / none needed).
              Same format as Grounding.clean_text: optional shadda, then one vowel.
    state   : "done"    -> fully decided by rules (marks may be "" = takes no mark)
              "partial" -> the marks given are certain, but more may be missing
                           (example: a sun letter gets a shadda, its vowel is unknown)
              "predict" -> nothing known, left for the ML model
    rules   : name of the rule that decided it (None if state == "predict")
"""

import json
import os
import sys
from collections import Counter

# ---------------------------------------------------------------- settings
_HERE = os.path.dirname(os.path.abspath(__file__))
_ASR_DIR = os.path.dirname(_HERE)
_REPO_ROOT = os.path.dirname(os.path.dirname(_ASR_DIR))
_REPO_PARQUET = os.path.join(_REPO_ROOT, "Final_Data", "Ashaar_lookup.parquet")

GROUNDING_DIR = _ASR_DIR if os.path.exists(os.path.join(_ASR_DIR, "Grounding.py")) else _HERE
PARQUET_PATH = (
    os.environ.get("BAHR_LOOKUP_PARQUET")
    or (_REPO_PARQUET if os.path.exists(_REPO_PARQUET) else r"D:\NLP Project\Ashaar_lookup.parquet")
)
TEXT_COLUMN = "shatr_1"
ML_OUTPUT_PATH = os.path.join(_HERE, "test_results", "ml_rows.parquet")   # where `build` writes the rows for the ML model
# learned-word table written by learn_words.py (sits next to this file, so it travels with the repo)
LEARNED_PATH = os.path.join(_HERE, "learned_words.json")

for _p in (_HERE, GROUNDING_DIR):
    if _p not in sys.path:
        sys.path.append(_p)

from Grounding import clean_text, strip_diacritics, STD_DIAC_SET


SHADDA = "\u0651"
UNKNOWN = "\u061F"  # used only inside the fixed-word table below (؟ = leave this letter to the model)
# the 14 sun letters, written as code points so the order can't get scrambled in RTL editors
SUN_LETTERS = {
    "\u062A",  # ت
    "\u062B",  # ث
    "\u062F",  # د
    "\u0630",  # ذ
    "\u0631",  # ر
    "\u0632",  # ز
    "\u0633",  # س
    "\u0634",  # ش
    "\u0635",  # ص
    "\u0636",  # ض
    "\u0637",  # ط
    "\u0638",  # ظ
    "\u0644",  # ل
    "\u0646",  # ن
}
FATHA, DAMMA, KASRA, SUKUN = "\u064E", "\u064F", "\u0650", "\u0652"
ALIF, LAM, WAW, ALEF_MAQSURA = "\u0627", "\u0644", "\u0648", "\u0649"  # ا ل و ى
YEH, BEH = "\u064A", "\u0628"  # ي ب
TA_MARBUTA = "\u0629"  # ة
HAMZA_BELOW = "\u0625"  # إ
ALIF_MADDA = "\u0622"  # آ
BEFORE_TA_SKIP = {ALIF, WAW, YEH, ALIF_MADDA, ALEF_MAQSURA}
HAMZA_PREFIX_ONE = {"\u0648", "\u0641", "\u0628", "\u0643", "\u0644"}  # و ف ب ك ل
HAMZA_PREFIX_TWO = {"\u0648\u0628", "\u0641\u0628", "\u0648\u0643", "\u0641\u0643", "\u0648\u0644", "\u0641\u0644"}
WASL_STEMS = (
    "\u0627\u0633\u062A",  # است
    "\u0627\u0628\u0646",  # ابن
    "\u0627\u0633\u0645",  # اسم
    "\u0627\u0645\u0631",  # امر (امرؤ/امرأة)
    "\u0627\u062B\u0646",  # اثن (اثنان/اثنتان)
)

# In fixed words, claim "this final alif / ya / alif maqsura takes no mark"?
# The data sometimes writes a mark there (لاَ ، فِيْ ، إذاً), so by default we leave it to the model.
CLAIM_NONE_ON_FINAL_LONG = False
ARTICLE = ALIF + LAM  # ال


# ------------------------------------------------------------- helpers
def is_letter(ch):
    return "\u0621" <= ch <= "\u064A"


def _norm_marks(m):
    """At most one shadda (first) followed by the last vowel / sukun."""
    shadda = SHADDA in m
    vowels = [c for c in m if c != SHADDA]
    return (SHADDA if shadda else "") + (vowels[-1] if vowels else "")


def split_marks(text):
    """Diacritized text -> (letters, marks). Spaces stay as entries with no marks."""
    letters, marks = [], []
    for ch in text:
        if ch in STD_DIAC_SET:
            if letters:
                marks[-1] += ch
        else:
            letters.append(ch)
            marks.append("")
    return letters, [_norm_marks(m) for m in marks]


# ------------------------------------------------------ fixed-word table
# Words whose diacritics never change. Written fully diacritized.
# A letter followed by ؟ is left for the model (its mark depends on context).
# A letter with no mark after it is decided as "takes no mark".
_FIXED_SOURCE = [
    "\u0641\u0650\u064A",  # فِي
    "\u0639\u064E\u0646\u061F",  # عَن؟
    "\u0639\u064E\u0644\u064E\u0649",  # عَلَى
    "\u0625\u0650\u0644\u064E\u0649",  # إِلَى
    "\u0625\u0650\u0644\u064E\u0651\u0627",  # إِلَّا
    "\u0644\u064E\u0646\u0652",  # لَنْ
    "\u0642\u064E\u062F\u061F",  # قَد؟
    "\u0647\u064E\u0644\u0652",  # هَلْ
    "\u0628\u064E\u0644\u0652",  # بَلْ
    "\u0643\u064E\u0645\u0652",  # كَمْ
    "\u0645\u064E\u0627",  # مَا
    "\u0644\u064E\u0627",  # لَا
    "\u064A\u064E\u0627",  # يَا
    "\u0630\u064E\u0627",  # ذَا
    "\u0647\u064E\u0630\u064E\u0627",  # هَذَا
    "\u0647\u064E\u0630\u0650\u0647\u061F",  # هَذِه؟
    "\u0630\u064E\u0644\u0650\u0643\u064E",  # ذَلِكَ
    "\u062D\u064E\u062A\u064E\u0651\u0649",  # حَتَّى
    "\u0625\u0650\u0630\u064E\u0627",  # إِذَا
    "\u0625\u0650\u0630\u061F",  # إِذ؟
    "\u0628\u064E\u064A\u0652\u0646\u061F",  # بَيْن؟
    "\u0644\u064E\u0648\u061F",  # لَو؟
    "\u0623\u064E\u0648\u061F",  # أَو؟
    "\u0644\u064E\u064A\u0652\u062A\u064E",  # لَيْتَ
    "\u0644\u064E\u0639\u064E\u0644\u064E\u0651",  # لَعَلَّ
    "\u0625\u0650\u0646\u064E\u0651\u0645\u064E\u0627",  # إِنَّمَا
    "\u0643\u064E\u064A\u0652\u0641\u064E",  # كَيْفَ
    "\u0623\u064E\u064A\u0652\u0646\u064E",  # أَيْنَ
    "\u0645\u064E\u062A\u064E\u0649",  # مَتَى
    "\u0623\u064E\u0646\u064E\u0627",  # أَنَا
    "\u0646\u064E\u062D\u0652\u0646\u064F",  # نَحْنُ
    "\u0623\u064E\u0646\u0652\u062A\u061F",  # أَنْت؟
    "\u0644\u064E\u0643\u0650\u0646\u061F",  # لَكِن؟
    "\u0627\u0644\u0644\u064E\u0651\u0647\u061F",  # اللَّه؟
    "\u0627\u0644\u064E\u0651\u0630\u0650\u064A",  # الَّذِي
    "\u0627\u0644\u064E\u0651\u062A\u0650\u064A",  # الَّتِي
    "\u0627\u0644\u064E\u0651\u0630\u0650\u064A\u0646\u064E",  # الَّذِينَ
    "\u0627\u0644\u064E\u0651\u0630\u0650\u0649",  # الَّذِى
    "\u0627\u0644\u064E\u0651\u062A\u0650\u0649",  # الَّتِى
    "\u0633\u064E\u0648\u0652\u0641\u064E",  # سَوْفَ
    "\u0644\u064E\u064A\u0652\u0633\u064E",  # لَيْسَ
    "\u062D\u064E\u064A\u0652\u062B\u064F",  # حَيْثُ
    "\u0645\u064F\u0646\u0652\u0630\u064F",  # مُنْذُ
    "\u0628\u064E\u0644\u064E\u0649",  # بَلَى
    "\u0625\u0650\u0644\u064E\u064A\u0652\u0643\u061F",  # إِلَيْك؟
    "\u0639\u064E\u0644\u064E\u064A\u0652\u0643\u061F",  # عَلَيْك؟
    "\u0639\u064E\u0646\u0652\u0647\u064F\u0645\u0652",  # عَنْهُمْ
    "\u0648\u064E\u0644\u064E\u0627",  # وَلَا
    "\u0641\u064E\u0644\u064E\u0627",  # فَلَا
    "\u0648\u064E\u0645\u064E\u0627",  # وَمَا
    "\u0641\u064E\u0645\u064E\u0627",  # فَمَا
    "\u0648\u064E\u0644\u064E\u0646\u0652",  # وَلَنْ
    "\u0641\u064E\u0644\u064E\u0646\u0652",  # فَلَنْ
    "\u0648\u064E\u0642\u064E\u062F\u061F",  # وَقَد؟
    "\u0648\u064E\u0647\u064E\u0644\u0652",  # وَهَلْ
    "\u0641\u064E\u0647\u064E\u0644\u0652",  # فَهَلْ
    "\u0648\u064E\u0641\u0650\u064A",  # وَفِي
    "\u0641\u064E\u0641\u0650\u064A",  # فَفِي
    "\u0648\u064E\u0639\u064E\u0644\u064E\u0649",  # وَعَلَى
    "\u0641\u064E\u0639\u064E\u0644\u064E\u0649",  # فَعَلَى
    "\u0648\u064E\u0625\u0650\u0644\u064E\u0649",  # وَإِلَى
    "\u0648\u064E\u0625\u0650\u0630\u064E\u0627",  # وَإِذَا
    "\u0641\u064E\u0625\u0650\u0630\u064E\u0627",  # فَإِذَا
    "\u0648\u064E\u0644\u064E\u0643\u0650\u0646\u061F",  # وَلَكِن؟
    "\u0648\u064E\u0639\u064E\u0646\u061F",  # وَعَن؟
    "\u0648\u064E\u0647\u064E\u0630\u064E\u0627",  # وَهَذَا
    "\u0641\u064E\u0647\u064E\u0630\u064E\u0627",  # فَهَذَا
    "\u0648\u064E\u0630\u064E\u0644\u0650\u0643\u064E",  # وَذَلِكَ
    "\u0641\u064E\u0630\u064E\u0644\u0650\u0643\u064E",  # فَذَلِكَ
    "\u0648\u064E\u0623\u064E\u0646\u064E\u0627",  # وَأَنَا
    "\u0648\u064E\u0646\u064E\u062D\u0652\u0646\u064F",  # وَنَحْنُ
    "\u0648\u064E\u0643\u064E\u064A\u0652\u0641\u064E",  # وَكَيْفَ
    "\u0641\u064E\u0643\u064E\u064A\u0652\u0641\u064E",  # فَكَيْفَ
    "\u0648\u064E\u0644\u064E\u064A\u0652\u062A\u064E",  # وَلَيْتَ
    "\u0641\u064E\u0644\u064E\u064A\u0652\u062A\u064E",  # فَلَيْتَ
    "\u0648\u064E\u062D\u064E\u062A\u064E\u0651\u0649",  # وَحَتَّى
    "\u0641\u064E\u062D\u064E\u062A\u064E\u0651\u0649",  # فَحَتَّى
    "\u0648\u064E\u0625\u0650\u0630\u061F",  # وَإِذ؟
    "\u0641\u064E\u0625\u0650\u0630\u061F",  # فَإِذ؟
    "\u0648\u064E\u0623\u064E\u064A\u0652\u0646\u064E",  # وَأَيْنَ
    "\u0648\u064E\u0645\u064E\u062A\u064E\u0649",  # وَمَتَى
    "\u0648\u064E\u0625\u0650\u0646\u064E\u0651\u0645\u064E\u0627",  # وَإِنَّمَا
    "\u0641\u064E\u0625\u0650\u0646\u064E\u0651\u0645\u064E\u0627",  # فَإِنَّمَا
    "\u0648\u064E\u0644\u064E\u0639\u064E\u0644\u064E\u0651",  # وَلَعَلَّ
    "\u0641\u064E\u0644\u064E\u0639\u064E\u0644\u064E\u0651",  # فَلَعَلَّ
    "\u0648\u064E\u0644\u064E\u064A\u0652\u0633\u064E",  # وَلَيْسَ
    "\u0641\u064E\u0644\u064E\u064A\u0652\u0633\u064E",  # فَلَيْسَ
    "\u0648\u064E\u0633\u064E\u0648\u0652\u0641\u064E",  # وَسَوْفَ
    "\u0641\u064E\u0633\u064E\u0648\u0652\u0641\u064E",  # فَسَوْفَ
    # Verified >=97% additions (checked on 25,475 well-diacritized poetry shatrs):
    "\u0641\u064E\u0648\u0652\u0642\u064E",  # فَوْقَ
    "\u062A\u064E\u062D\u0652\u062A\u064E",  # تَحْتَ
    "\u0639\u0650\u0646\u0652\u062F\u064E",  # عِنْدَ
    "\u062D\u0650\u064A\u061F\u0646\u064E",  # حِينَ (ي left open in case of sukun)
    "\u0643\u064F\u0644\u064E\u0651\u0645\u064E\u0627",  # كُلَّمَا
    "\u0643\u064E\u0623\u064E\u0646\u064E\u0651",  # كَأَنَّ
    "\u062A\u0650\u0644\u0652\u0643\u064E",  # تِلْكَ
    "\u0647\u064F\u0648\u064E",  # هُوَ
    "\u0647\u0650\u064A\u064E",  # هِيَ
    "\u0645\u064E\u0627\u0630\u064E\u0627",  # مَاذَا
    "\u0644\u0650\u0645\u064E\u0627\u0630\u064E\u0627",  # لِمَاذَا
    "\u0628\u0650\u0645\u064E\u0627",  # بِمَا
    "\u0645\u0650\u0645\u064E\u0651\u0627",  # مِمَّا
    "\u0639\u064E\u0645\u064E\u0651\u0627",  # عَمَّا
    "\u0647\u064F\u0646\u064E\u0627",  # هُنَا
    "\u0647\u064F\u0646\u064E\u0627\u0643\u064E",  # هُنَاكَ
    "\u0623\u064F\u0648\u061F\u0644\u064E\u0626\u0650\u0643\u064E",  # أُولَئِكَ (و left open)
    "\u0628\u0650\u0644\u064E\u0627",  # بِلَا
    "\u0643\u064E\u0645\u064E\u0627",  # كَمَا
    "\u0643\u064E\u0623\u064E\u0646\u064E\u0651\u0645\u064E\u0627",  # كَأَنَّمَا
    "\u0641\u064E\u0623\u064E\u064A\u0652\u0646\u064E",  # فَإِيْنَ/فَأَيْنَ
    "\u0643\u064F\u0646\u0652\u062A\u061F",  # كُنْت؟
    "\u0643\u064F\u0646\u0652\u062A\u064F\u0645\u061F",  # كُنْتُم؟
    "\u0643\u064F\u0646\u064E\u0651\u0627",  # كُنَّا
    "\u0641\u0650\u064A\u061F\u0647\u0650",  # فِيهِ
    "\u0641\u0650\u064A\u061F\u0647\u064E\u0627",  # فِيهَا
    "\u0641\u0650\u064A\u061F\u0647\u0650\u0645\u0652",  # فِيهِمْ
    "\u0628\u0650\u0647\u0650",  # بِهِ
    "\u0628\u0650\u0647\u064E\u0627",  # بِهَا
    "\u0628\u0650\u0647\u0650\u0645\u0652",  # بِهِمْ
    "\u0644\u064E\u0647\u064F",  # لَهُ
    "\u0644\u064E\u0647\u064E\u0627",  # لَهَا
    "\u0644\u064E\u0647\u064F\u0645\u0652",  # لَهُمْ
    "\u0645\u0650\u0646\u0652\u0647\u064F",  # مِنْهُ
    "\u0645\u0650\u0646\u0652\u0647\u064E\u0627",  # مِنْهَا
    "\u0645\u0650\u0646\u0652\u0647\u064F\u0645\u0652",  # مِنْهُمْ
    "\u0639\u064E\u0646\u0652\u0647\u064F",  # عَنْهُ
    "\u0639\u064E\u0646\u0652\u0647\u064E\u0627",  # عَنْهَا
    "\u0625\u0650\u0644\u064E\u064A\u0652\u0647\u0650",  # إِلَيْهِ
    "\u0625\u0650\u0644\u064E\u064A\u0652\u0647\u064E\u0627",  # إِلَيْهَا
    "\u0625\u0650\u0644\u064E\u064A\u0652\u0647\u0650\u0645\u0652",  # إِلَيْهِمْ
    "\u0639\u064E\u0644\u064E\u064A\u0652\u0647\u064E\u0627",  # عَلَيْهَا
    "\u0639\u064E\u0644\u064E\u064A\u0652\u0647\u0650\u0645\u0652",  # عَلَيْهِمْ
    "\u0639\u064E\u0644\u064E\u064A\u0652\u0647\u061F",  # عَلَيْه؟ (last هـ left for ML: عليهِ vs عليهْ)
]

_CONJ_FIXED_TARGETS = [
    "\u0641\u064E\u0648\u0652\u0642\u064E",  # فَوْقَ
    "\u062A\u064E\u062D\u0652\u062A\u064E",  # تَحْتَ
    "\u0639\u0650\u0646\u0652\u062F\u064E",  # عِنْدَ
    "\u062D\u0650\u064A\u061F\u0646\u064E",  # حِينَ
    "\u0643\u064F\u0644\u064E\u0651\u0645\u064E\u0627",  # كُلَّمَا
    "\u0643\u064E\u0623\u064E\u0646\u064E\u0651",  # كَأَنَّ
    "\u062A\u0650\u0644\u0652\u0643\u064E",  # تِلْكَ
    "\u0647\u064F\u0648\u064E",  # هُوَ
    "\u0647\u0650\u064A\u064E",  # هِيَ
    "\u062D\u064E\u064A\u0652\u062B\u064F",  # حَيْثُ
    "\u0641\u0650\u064A\u061F\u0647\u0650",  # فِيهِ
    "\u0641\u0650\u064A\u061F\u0647\u064E\u0627",  # فِيهَا
    "\u0641\u0650\u064A\u061F\u0647\u0650\u0645\u0652",  # فِيهِمْ
    "\u0628\u0650\u0647\u0650",  # بِهِ
    "\u0628\u0650\u0647\u064E\u0627",  # بِهَا
    "\u0628\u0650\u0647\u0650\u0645\u0652",  # بِهِمْ
    "\u0644\u064E\u0647\u064F",  # لَهُ
    "\u0644\u064E\u0647\u064E\u0627",  # لَهَا
    "\u0644\u064E\u0647\u064F\u0645\u0652",  # لَهُمْ
    "\u0645\u0650\u0646\u0652\u0647\u064F",  # مِنْهُ
    "\u0645\u0650\u0646\u0652\u0647\u064E\u0627",  # مِنْهَا
    "\u0645\u0650\u0646\u0652\u0647\u064F\u0645\u0652",  # مِنْهُمْ
    "\u0639\u064E\u0646\u0652\u0647\u064F",  # عَنْهُ
    "\u0639\u064E\u0646\u0652\u0647\u064E\u0627",  # عَنْهَا
    "\u0625\u0650\u0644\u064E\u064A\u0652\u0647\u0650",  # إِلَيْهِ
    "\u0625\u0650\u0644\u064E\u064A\u0652\u0647\u064E\u0627",  # إِلَيْهَا
    "\u0625\u0650\u0644\u064E\u064A\u0652\u0647\u0650\u0645\u0652",  # إِلَيْهِمْ
    "\u0639\u064E\u0644\u064E\u064A\u0652\u0647\u064E\u0627",  # عَلَيْهَا
    "\u0639\u064E\u0644\u064E\u064A\u0652\u0647\u0650\u0645\u0652",  # عَلَيْهِمْ
    "\u0639\u064E\u0644\u064E\u064A\u0652\u0647\u061F",  # عَلَيْه؟
    "\u0647\u064F\u0646\u064E\u0627",  # هُنَا
    "\u0647\u064F\u0646\u064E\u0627\u0643\u064E",  # هُنَاكَ
    "\u0643\u064E\u0645\u064E\u0627",  # كَمَا
    "\u0645\u0650\u0645\u064E\u0651\u0627",  # مِمَّا
    "\u0639\u064E\u0645\u064E\u0651\u0627",  # عَمَّا
]
for _c_src in _CONJ_FIXED_TARGETS:
    _FIXED_SOURCE.append("\u0648\u064E" + _c_src)  # وَ + ...
    _FIXED_SOURCE.append("\u0641\u064E" + _c_src)  # فَ + ...



def _parse_fixed(src):
    letters, marks, unknown = [], [], []
    for ch in src:
        if ch == UNKNOWN:
            unknown[-1] = True
        elif ch in STD_DIAC_SET:
            marks[-1] += ch
        else:
            letters.append(ch)
            marks.append("")
            unknown.append(False)
    spec = [None if u else _norm_marks(m) for m, u in zip(marks, unknown)]
    if not CLAIM_NONE_ON_FINAL_LONG and spec and spec[-1] == "" and letters[-1] in (ALIF, YEH, ALEF_MAQSURA):
        spec[-1] = None
    return "".join(letters), spec


FIXED_WORDS = dict(_parse_fixed(s) for s in _FIXED_SOURCE)

ARTICLE_PREFIX_MARK = {
    "\u0648": FATHA,  # و
    "\u0641": FATHA,  # ف
    "\u0643": FATHA,  # ك
    "\u0628": KASRA,  # ب
}
# words that start with ال but are NOT the article (إليه، إليها ... written without the hamza)
NOT_ARTICLE = {
    "\u0627\u0644\u064A\u0647",  # اليه
    "\u0627\u0644\u064A\u0647\u0627",  # اليها
    "\u0627\u0644\u064A\u0647\u0645",  # اليهم
    "\u0627\u0644\u064A\u0647\u0645\u0627",  # اليهما
    "\u0627\u0644\u064A\u0643",  # اليك
    "\u0627\u0644\u064A\u0643\u0645",  # اليكم
    "\u0627\u0644\u064A\u0646\u0627",  # الينا
}

# words that start with و/ف/ب/ك + ال but are NOT "prefix + the article"
PREFIXED_NOT_ARTICLE = {
    "\u0628\u0627\u0644\u063A",  # بالغ
    "\u0628\u0627\u0644\u063A\u0629",  # بالغة
    "\u0641\u0627\u0644\u062D",  # فالح
    "\u0643\u0627\u0644\u062D",  # كالح
    "\u0648\u0627\u0644\u062F\u0627\u0646",  # والدان
    "\u0648\u0627\u0644\u062F\u0629",  # والدة
    "\u0648\u0627\u0644\u062F\u064A",  # والدي
    "\u0648\u0627\u0644\u062F\u064A\u0646",  # والدين
    "\u0628\u0627\u0644\u063A\u0627",  # بالغا
    "\u0643\u0627\u0644\u062D\u0627",  # كالحا
    "\u0648\u0627\u0644\u0647\u0629",  # والهة
    "\u0648\u0627\u0644\u0647\u0627",  # والها
    "\u0648\u0627\u0644\u064A\u0627",  # واليا
    "\u0648\u0627\u0644\u062F\u0647",  # والده
    "\u0648\u0627\u0644\u062F\u0643",  # والدك
    "\u0648\u0627\u0644\u062F\u0627",  # والدا
    "\u0648\u0627\u0644\u062F\u0647\u0627",  # والدها
    "\u0648\u0627\u0644\u062F\u0646\u0627",  # والدنا
    "\u0648\u0627\u0644\u062F\u062A\u0647",  # والدته
    "\u0648\u0627\u0644\u062F\u062A\u064A",  # والدتي
    "\u0648\u0627\u0644\u062F\u062A\u0643",  # والدتك
    "\u0648\u0627\u0644\u062F\u062A\u0647\u0627",  # والدتها
    "\u0648\u0627\u0644\u062F\u0627\u0647",  # والداه
    "\u0648\u0627\u0644\u062F\u0627\u064A",  # والداي
    "\u0648\u0627\u0644\u063A",  # والغ
    "\u0648\u0627\u0644\u063A\u0629",  # والغة
    "\u0648\u0627\u0644\u0647",  # واله
    "\u0628\u0627\u0644\u063A\u0648\u0646",  # بالغون
    "\u0628\u0627\u0644\u063A\u064A\u0646",  # بالغين
    "\u0628\u0627\u0644\u063A\u0627\u062A",  # بالغات
}
# Form VIII (افتعل) stems with prefixed و/ف/ب/ك where الت is NOT الـ + ت
for _stem in (
    "\u0627\u0644\u062A\u0641\u062A",      # التفت
    "\u0627\u0644\u062A\u0641\u062A\u062A",  # التفتت
    "\u0627\u0644\u062A\u0641\u062A\u0648\u0627",  # التفتوا
    "\u0627\u0644\u062A\u0642\u0649",      # التقى
    "\u0627\u0644\u062A\u0642\u062A",      # التقت
    "\u0627\u0644\u062A\u0642\u064A\u0627",  # التقيا
    "\u0627\u0644\u062A\u0642\u0648\u0627",  # التقوا
    "\u0627\u0644\u062A\u0647\u0628",      # التهب
    "\u0627\u0644\u062A\u0647\u0628\u062A",  # التهبت
    "\u0627\u0644\u062A\u062D\u0645",      # التحم
    "\u0627\u0644\u062A\u062D\u0645\u062A",  # التحمت
    "\u0627\u0644\u062A\u062D\u0641",      # التحف
    "\u0627\u0644\u062A\u0645\u0633",      # التمس
    "\u0627\u0644\u062A\u0645\u0633\u062A",  # التمست
    "\u0627\u0644\u062A\u0632\u0645",      # التزم
    "\u0627\u0644\u062A\u0632\u0645\u062A",  # التزمت
    "\u0627\u0644\u062A\u062C\u0623",      # التجأ
    "\u0627\u0644\u062A\u062C\u0623\u062A",  # التجأت
    "\u0627\u0644\u062A\u0623\u0645",      # التأم
    "\u0627\u0644\u062A\u0628\u0633",      # التبس
    "\u0627\u0644\u062A\u0628\u0633\u062A",  # التبست
    "\u0627\u0644\u062A\u0635\u0642",      # التصق
    "\u0627\u0644\u062A\u0642\u0637",      # التقط
    "\u0627\u0644\u062A\u0648\u0649",      # التوى
    "\u0627\u0644\u062A\u0648\u062A",      # التوت
):
    for _px in ARTICLE_PREFIX_MARK:
        PREFIXED_NOT_ARTICLE.add(_px + _stem)

# two prefix letters before the article: وَ/فَ + بِ + ال  (e.g. وَبِالْهَجْرِ)
CONJ_LETTERS = {"\u0648", "\u0641"}          # و ف
BEH_LETTER = "\u0628"                          # ب
# the lam of "for" + the article is written لل (the article's alif is dropped): لِلْحُبِّ / لِلشَّمْسِ
LAM_LAM = "\u0644\u0644"
# words that start with لل but are NOT "for + the article" (the name of God: لِلَّهِ, shadda on the 2nd lam)
LAM_NOT_ARTICLE = {
    "\u0644\u0644\u0647",  # لله
}

# وَ/فَ/بِ/كَ + الَّذِي / الَّتِي / الَّذِينَ (the shadda is on the lam here)
for _src in (
    "\u0627\u0644\u064E\u0651\u0630\u0650\u064A",                  # الَّذِي
    "\u0627\u0644\u064E\u0651\u062A\u0650\u064A",                  # الَّتِي
    "\u0627\u0644\u064E\u0651\u0630\u0650\u064A\u0646\u064E",    # الَّذِينَ
    "\u0627\u0644\u064E\u0651\u0630\u0650\u0649",                  # الَّذِى
    "\u0627\u0644\u064E\u0651\u062A\u0650\u0649",                  # الَّتِى
):
    _plain, _spec = _parse_fixed(_src)
    for _letter, _mark in ARTICLE_PREFIX_MARK.items():
        FIXED_WORDS[_letter + _plain] = [_mark] + _spec
    for _c in CONJ_LETTERS:                       # وَبِالَّذِي / فَبِالَّتِي
        FIXED_WORDS[_c + BEH_LETTER + _plain] = [FATHA, KASRA] + _spec
    FIXED_WORDS["\u0644" + _plain[1:]] = [KASRA] + _spec[1:]               # لِلَّذِي / لِلَّتِي
    for _c in CONJ_LETTERS:                       # وَلِلَّذِي / فَلِلَّتِي
        FIXED_WORDS[_c + "\u0644" + _plain[1:]] = [FATHA, KASRA] + _spec[1:]


# ------------------------------------------------------- learned words
# plain word -> one entry per letter: None = unknown (left to the model),
# "" = takes no mark, otherwise the mark (shadda first, then the vowel).
# Built by learn_words.py from diacritized data. If the file is missing, this stays empty
# and the rules behave exactly as before.
LEARNED_WORDS = {}


def load_learned(path=LEARNED_PATH):
    LEARNED_WORDS.clear()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            LEARNED_WORDS.update(json.load(f))
    return len(LEARNED_WORDS)


load_learned()


# --------------------------------------------------------------- rules
def _decide_word(word):
    n = len(word)
    marks = [""] * n
    state = ["predict"] * n
    rules = [None] * n

    def put(i, m, st, rule):
        if state[i] == "predict":
            marks[i], state[i], rules[i] = m, st, rule

    # R1: fixed words (complete override)
    """
    الكلمات الثابتة 
    """
    spec = FIXED_WORDS.get(word)
    if spec is not None:
        for i, m in enumerate(spec):
            if m is not None:
                put(i, m, "done", "fixed_word")
        return marks, state, rules

    # R2: the article ال (silent alif; sun letter -> shadda; moon letter -> sukun on lam)
    """
    تشكيل "ال" التعريف والحروف المتصلة قبلها، بالإضافة إلى التمييز بين اللام الشمسية واللام القمرية:

1. تحديد موقع "ال" في بداية الكلمة (المتغير a)

الحالة الأولى (a = 0): الكلمة تبدأ مباشرة بـ "ال"، وطولها 4 حروف على الأقل (n >= 4)، وليست في قائمة الاستثناءات NOT_ARTICLE (مثل كلمات: اليه، اليها، اليك...).

الحالة الثانية (a = 1): الكلمة تبدأ بحرف متصل واحد من ARTICLE_PREFIX_MARK (و / ف / ك بالفتحة، أو ب بالكسرة) يليه "ال"، وطولها 5 حروف على الأقل، وليست في PREFIXED_NOT_ARTICLE (مثل: بالغ، والدة، فالح...).
هنا يتم تشكيل الحرف الأول ((أي الحرف الذي يسبق "ال" مباشرةً في بداية الكلمة)) بالحركة المناسبة وتكون حالته "done".

الحالة الثالثة (a = 2): الكلمة تبدأ بحرف عطف (و أو ف) + حرف الباء (ب) + "ال"، وطولها 6 حروف على الأقل، مع استبعاد الكلمات الموجودة في PREFIXED_NOT_ARTICLE أو FIXED_WORDS.
هنا يأخذ الحرف الأول فتحة، والباء كسرة، وحالتهما "done".

------------------------------------------------------------------------------------------

2. تشكيل "ال" والحرف الذي بعدها (عند تحقق إحدى الحالات الثلاث)

ألف "ال" (word[a]): تُوضع بدون حركة ("") وحالتها "done" (لأنها ألف وصل لا تحمل تشكيلاً).
فحص الحرف الذي يلي اللام (word[a + 2]):

إذا كان حرفاً شمسياً (SUN_LETTERS):     
اللام (word[a + 1]): بدون حركة ("") وحالتها "done".         
        الحرف الشمسي (word[a + 2]): يأخذ شدّة (SHADDA) فقط، وتكون حالته "partial" (أي جزئي؛ لأننا متأكدون من الشدة، لكن الحركة التي عليها — فتحة أو ضمة أو كسرة — يحددها نموذج الـ ML لاحقاً).
        
إذا كان حرفاً قمرياً:                   
اللام (word[a + 1]): تأخذ سكون (SUKUN) وحالتها "done".      
    """
    a = None
    if word.startswith(ARTICLE) and n >= 4 and word not in NOT_ARTICLE:
        a = 0
    elif n >= 5 and word[0] in ARTICLE_PREFIX_MARK and word[1:3] == ARTICLE \
            and word not in PREFIXED_NOT_ARTICLE:
        a = 1
        put(0, ARTICLE_PREFIX_MARK[word[0]], "done", "article_prefix_letter")
    elif n >= 6 and word[0] in CONJ_LETTERS and word[1] == BEH_LETTER and word[2:4] == ARTICLE \
            and word[1:] not in PREFIXED_NOT_ARTICLE and word[2:] not in FIXED_WORDS:
        a = 2                                   # وَ/فَ + بِ + ال
        put(0, FATHA, "done", "article_prefix2_letter")
        put(1, KASRA, "done", "article_prefix2_letter")
    if a is not None:
        base = ("article", "article_prefixed", "article_prefixed2")[a]
        put(a, "", "done", base + "_alif")
        if word[a + 2] in SUN_LETTERS:
            put(a + 1, "", "done", base + "_sun_lam")
            put(a + 2, SHADDA, "partial", base + "_sun_shadda")
        else:
            put(a + 1, SUKUN, "done", base + "_moon_lam")

    # R2b: the lam of "for" + the article, written لل (no alif). The 2nd lam is the article's lam.
    """
    تُعالج القاعدة R2b حالة دخول لام الجر ("لِـ") على كلمة تبدأ بـ "ال" التعريف؛ فعند اتصالهما تُحذف ألف "ال" كتابةً وتُكتب الكلمة بلامين متتاليتين في بدايتها (LAM_LAM) مثل: لِلْحُبِّ، لِلشَّمْسِ.

        1. تحديد موضع اللامين (lm)
    
             يفحص الكود حالتين:
    
    الحالة الأولى (lm = 0):             
    الكلمة تبدأ بـ LAM_LAM (لامين) وطولها 4 حروف على الأقل (n >= 4).                  
    ليست في قائمة الاستثناءات LAM_NOT_ARTICLE (مثل كلمة: لله؛ لأن الشدة فيها على اللام الثانية وليست لام تعريف).                   
                         ("u0627" + word[1:]) not in FIXED_WORDS: يُعيد الألف قبل اللام الثانية ليتأكد أن الكلمة ليست من الأسماء الموصولة (مثل: الَّذِي، الَّتِي) الموجودة أصلاً في FIXED_WORDS (لأن تلك الكلمات عُولجت بالفعل في القاعدة الأولى R1).
  
  
                  الحالة الثانية (lm = 1):
                         الكلمة تبدأ بحرف عطف من CONJ_LETTERS (و أو ف) يليه LAM_LAM، وطولها 5 حروف على الأقل، مع نفس الاستثناءات.
    هنا يضع فتحة على حرف العطف (word[0]) ويجعل حالته "done".                     
                     
         2. وضع التشكيل عند تحقق إحدى الحالتين (if lm is not None)
                      اللام الأولى (word[lm]): تأخذ كسرة (KASRA) وحالتها "done" (هذه هي لام الجر: "لِـ").
                      
    اللام الثانية (word[lm + 1]): تُترك عمداً بدون قرار ("predict") لنموذج الـ ML.                     
                                     السبب: عند الاختبار على البيانات، كانت الدقة عليها غير مضمونة (82.8% لعدم وجود حركة، و93.8% للسكون)؛
                                                                     لأن البيانات أحياناً تكتب سكوناً على اللام الثانية حتى قبل الحرف الشمسي،
                                 وأحياناً يكون أصل الكلمة نفسه يبدأ بلام (مثل: لِلَّيْلِ) فتبدو كتابتها متطابقة لكن اللام الثانية تحمل شدّة أو حركة.
                                              
                                                         الحرف الذي بعد اللام الثانية (word[lm + 2]):
                                                            إذا كان من الحروف الشمسية (SUN_LETTERS)،
        يأخذ شدّة (SHADDA) وتكون حالته "partial" (أي الشدة مؤكدة، والحركة القصيرة تُترك لنموذج الـ ML).
    """

    # Skipped for لِلَّذِي / لِلَّتِي ... (the shadda sits on the lam there): those are in FIXED_WORDS with ال.
    lm = None
    if n >= 4 and word.startswith(LAM_LAM) and word not in LAM_NOT_ARTICLE \
            and ("\u0627" + word[1:]) not in FIXED_WORDS:
        lm = 0
    elif n >= 5 and word[0] in CONJ_LETTERS and word[1:3] == LAM_LAM \
            and word[1:] not in LAM_NOT_ARTICLE and ("\u0627" + word[2:]) not in FIXED_WORDS:
        lm = 1
        put(0, FATHA, "done", "article_lam_conj")
    if lm is not None:
        put(lm, KASRA, "done", "article_lam_prefix")
        # The 2nd lam is deliberately NOT decided. On held-out data the claim was only 82.8% (no mark) and
        # 93.8% (sukun): the data often writes a sukun on it before a sun letter, and when the noun itself
        # starts with lam (لِلَّيْلِ, لِلُقْيَاكَ) the spelling is the same but the lam carries a shadda or a vowel.
        if word[lm + 2] in SUN_LETTERS:
            put(lm + 2, SHADDA, "partial", "article_lam_sun_shadda")

    # R3: long vowel alif (not word-initial, not after waw).
    """
    تُعالج القاعدة الثالثة (R3) ألف المد الواقعة في وسط الكلمة:
    
    1. نطاق البحث (range(1, n - 1))
يبدأ من الحرف الثاني (1) لأن الألف في أول الكلمة ليست ألف مد.
ينتهي قبل الحرف الأخير (n - 1) لأن الألف في نهاية الكلمة تُترك لنموذج الـ ML (فقد يوضع عليها تنوين فتح في البيانات مثل: يوماً).

2. الشروط والاستثناءات

لكي تُعتبر الألف (word[i]) ألف مد:

ألا يكون الحرف الذي قبلها (word[i - 1]) واواً (و) أو ألفاً (ا).
استثناء خاص: إذا كانت الألف في الموضع الثاني (i == 1) والحرف الأول هو ب أو ل (مثل كلمة: لابن = لِـ + ابْن)، فهذه الألف ليست ألف مد بل ألف وصل، لذلك يتجاهلها الكود (continue).
    
    
    3. القرار الذي تضعه القاعدة
    حرف الألف (word[i]): يُوضع بدون حركة ("") وتكون حالته "done" باسم "alif_long".
الحرف الذي قبل الألف (word[i - 1]): يأخذ فتحة (FATHA) وتكون حالته "partial" باسم "fatha_before_alif".
لماذا "partial"؟ لأننا متأكدون من الفتحة، لكن الحرف نفسه قد يكون عليه شدّة أيضاً، فتُترك إمكانية إضافة الشدة لنموذج الـ ML.
(ولأن الدالة put لا تكتب إلا على الحروف التي حالتها "predict"، فإن أي حرف تم حسمه مسبقاً في R1 أو R2 لن يتأثر).
    """

    # A word-FINAL alif is left to the model: the data puts tanwin fath on it (يوماً).
    # Also skip initial wasl-alif stems after prefixes (لابن، وباسم، واستمع، فاستغفر...).
    for i in range(1, n - 1):
        if word[i] == ALIF and word[i - 1] not in (WAW, ALIF):
            if i == 1 and word[0] in HAMZA_PREFIX_ONE and (
                word[0] in (BEH, LAM) or word[1:].startswith(WASL_STEMS)
            ):
                continue
            if i == 2 and word[:2] in HAMZA_PREFIX_TWO and word[2:].startswith(WASL_STEMS):
                continue
            put(i, "", "done", "alif_long")
            put(i - 1, FATHA, "partial", "fatha_before_alif")

    # (word-final alif maqsura is also left to the model: tanwin can sit on it, e.g. فتىً)

    # R3b: letter before taa marbuta (ة) takes fatha unless preceded by a long vowel (ا/و/ي/آ/ى).
    for i in range(1, n):
        if word[i] == TA_MARBUTA and word[i - 1] not in BEFORE_TA_SKIP:
            put(i - 1, FATHA, "partial", "fatha_before_ta_marbuta")

    # R3c: explicit hamza below alif (إ) at word start or after standard prefixes takes kasra.
    for i, ch in enumerate(word):
        if ch == HAMZA_BELOW and (
            i == 0
            or (i == 1 and word[0] in HAMZA_PREFIX_ONE)
            or (i == 2 and word[:2] in HAMZA_PREFIX_TWO)
        ):
            put(i, KASRA, "done", "hamza_kasra")

    # R3d: pronoun suffix ـها (len >= 4, not الـ, preceded by consonant) -> هـ takes fatha (99.6% verified).
    if n >= 4 and word.endswith("\u0647\u0627") and not word.startswith(ARTICLE) and word[-3] not in (ALIF, WAW, YEH):
        put(n - 2, FATHA, "partial", "fatha_before_pron_ha")

    # R3e: letter before final alef maqsura (ى) on >= 4-char words takes fatha (96.7% verified).
    if (
        n >= 4
        and word.endswith(ALEF_MAQSURA)
        and word[-2] not in (ALIF, WAW, YEH)
        and word not in ("\u0627\u0644\u062A\u0649", "\u0627\u0644\u0630\u0649", "\u0627\u0644\u0639\u0631\u0628\u0649")
    ):
        put(n - 2, FATHA, "partial", "fatha_before_alef_maqsura")

    # R3f: Form-X prefix مستـ / المستـ (مُسْتَـ, 99.6% verified).
    if n >= 6 and word.startswith("\u0645\u0633\u062A"):
        put(0, DAMMA, "done", "prefix_mustaf")
        put(1, SUKUN, "done", "prefix_mustaf")
        put(2, FATHA, "done", "prefix_mustaf")
    elif n >= 8 and word.startswith("\u0627\u0644\u0645\u0633\u062A"):
        put(2, DAMMA, "done", "prefix_mustaf")
        put(3, SUKUN, "done", "prefix_mustaf")
        put(4, FATHA, "done", "prefix_mustaf")

    # R4: letters that always carry the same mark in this word in the training data.
    """
    تُعالج القاعدة الرابعة (R4) الحروف التي تثبت حركتها دائماً في الكلمات المتكررة بالبيانات، وذلك باستخدام جدول LEARNED_WORDS المحمَّل من ملف learned_words.json
    
    البحث في القاموس (LEARNED_WORDS.get(word)):
هذا القاموس بناه ملف learn_words.py مسبقاً من الأبيات المشكولة، ويحتوي على الكلمات المتكررة (10 مرات على الأقل) مع تحديد كل حرف ثبتت حركته بنسبة 99% فأكثر (وترك الحروف المتغيرة — مثل آخر حرف حسب الإعراب — بقيمة None).

التحقق من التطابق (spec is not None and len(spec) == n):
يتأكد أن الكلمة موجودة في القاموس وأن عدد عناصر القائمة spec يطابق عدد حروف الكلمة n.

تطبيق الحركات الثابتة:
يمر على كل حرف i: إذا كانت قيمته m ليست None (سواء كانت حركة معيّنة أو "" بمعنى لا يأخذ حركة)، يضعها بحالة "done" واسم القاعدة "learned_word".

لماذا تأتي R4 في النهاية؟
لأن الدالة put لا تكتب إلا على الحروف التي ما زالت حالتها "predict". وبذلك فإن R4 لا تلغي أو تعدّل أي قرار اتخذته القواعد الأقوى قبلها (R1 و R2 و R3)، بل تملأ فقط الفراغات المتبقية.
    """

    # It runs last and put() only fills letters still undecided, so R1-R3 are never overridden.
    spec = LEARNED_WORDS.get(word)
    if spec is not None and len(spec) == n:
        for i, m in enumerate(spec):
            if m is not None:
                put(i, m, "done", "learned_word")

    return marks, state, rules


def prepare_shatr(text):
    """Plain shatr (diacritics are stripped first) -> per-character letters/marks/state/rules."""
    plain = strip_diacritics(text)
    letters, marks, state, rules = [], [], [], []
    for w_idx, word in enumerate(plain.split(" ")):
        if w_idx > 0:
            letters.append(" ")
            marks.append("")
            state.append("done")
            rules.append(None)
        if not word:
            continue
        m, s, r = _decide_word(word)
        letters.extend(word)
        marks.extend(m)
        state.extend(s)
        rules.extend(r)
    return {"letters": letters, "marks": marks, "state": state, "rules": rules}


def render(result):
    """Rebuild a readable string from the decided marks (for eyeballing)."""
    return "".join(l + (m if s != "predict" else "")
                   for l, m, s in zip(result["letters"], result["marks"], result["state"]))


# ---------------------------------------------------------- evaluation
"""
Evaluation helpers: measure rule accuracy against already-diacritized verses.

- mark_ratio(s)
    Returns (number of standard diacritics / number of Arabic letters) in `s`.
    Used to filter out undiacritized or lightly diacritized verses before testing.

- _word_at(letters, i)
    Given a list of characters `letters` and an index `i`, walks left and right
    to return the full plain word containing position `i` (for mismatch reporting).

- _parts(m)
    Splits a mark string `m` into `(has_shadda, rest)` where `has_shadda` is a
    bool and `rest` is the vowel, sukun, or tanwin without shadda.

- compare(pred, act)
    Compares one rule decision (`pred`) against the mark in the dataset (`act`)
    and returns `(verdict, shadda_omitted)`:
      * "ok"         : dataset agrees with the rule
      * "wrong"      : dataset has a conflicting mark or vowel
      * "unverified" : dataset omitted the mark (or omitted the shadda)

- evaluate(texts, top_mismatches=20)
    Runs `prepare_shatr` on each diacritized shatr in `texts`, compares every
    rule-decided letter against the dataset using `compare`, and prints:
      1) how many verses aligned and % of letters decided by rules,
      2) a per-rule accuracy table (mark claims, "no mark" claims, omitted marks),
      3) the most frequent disagreements overall and per rule.
"""

def mark_ratio(s):
    s = str(s)
    letters = sum(1 for c in s if is_letter(c))
    marks = sum(1 for c in s if c in STD_DIAC_SET)
    return marks / letters if letters else 0


def _word_at(letters, i):
    l = i
    while l > 0 and letters[l - 1] != " ":
        l -= 1
    r = i
    while r < len(letters) - 1 and letters[r + 1] != " ":
        r += 1
    return "".join(letters[l:r + 1])


def _parts(m):
    """marks -> (has_shadda, vowel_or_sukun_or_tanwin)"""
    return SHADDA in m, "".join(c for c in m if c != SHADDA)


def compare(pred, act):
    """
    Compare one rule decision with the marks written in the data.
    Returns (verdict, shadda_omitted) where verdict is:
        "ok"         the data agrees
        "wrong"      the data contradicts the rule
        "unverified" the data has no mark there, or omits the part we claim
                     (many verses leave out a shadda or the vowel next to it)
    """
    if pred == "":
        return ("ok" if act == "" else "wrong"), False
    if act == "":
        return "unverified", False
    ps, pv = _parts(pred)
    as_, av = _parts(act)
    verdicts = []
    if ps:
        verdicts.append("ok" if as_ else "skip")
    if pv:
        verdicts.append(("ok" if av == pv else "wrong") if av else "skip")
    shadda_omitted = ps and not as_
    if "wrong" in verdicts:
        return "wrong", shadda_omitted
    if "ok" in verdicts:
        return "ok", shadda_omitted
    return "unverified", shadda_omitted


def evaluate(texts, top_mismatches=20):
    """texts: iterable of diacritized shatrs. Compares rule decisions with the marks in the data."""
    stats = {}
    mismatches = Counter()
    total_letters = decided_letters = verses = skipped = 0

    for v in texts:
        lo, mo = split_marks(clean_text(v, keep_diacritics=True))
        out = prepare_shatr(v)
        if out["letters"] != lo:
            skipped += 1
            continue
        verses += 1
        for i, ch in enumerate(lo):
            if not is_letter(ch):
                continue
            total_letters += 1
            rule = out["rules"][i]
            if rule is None:
                continue
            decided_letters += 1
            pred, act = out["marks"][i], mo[i]
            verdict, shadda_omitted = compare(pred, act)
            st = stats.setdefault(rule, Counter())
            st["decided"] += 1
            kind = "none" if pred == "" else "mark"       # "takes no mark" claims vs real marks
            st[f"{kind}_{verdict}"] += 1
            if shadda_omitted:
                st["shadda_omitted"] += 1
            if verdict == "wrong":
                mismatches[(rule, _word_at(lo, i), f"pred={pred or 'none'}", f"data={act}")] += 1

    print(f"verses used: {verses}   skipped (letters did not align): {skipped}")
    print(f"letters decided by rules: {decided_letters} / {total_letters} "
          f"= {100 * decided_letters / max(total_letters, 1):.1f}%\n")
    print("mark claims = a specific mark; none claims = 'this letter takes no mark'")
    print("acc % counts only cases where the data disagrees or agrees; 'data omits' = data has no mark / no shadda there\n")
    head = f"{'rule':26s}{'decided':>8s}{'mark ok':>9s}{'mark bad':>9s}{'acc %':>7s}{'none ok':>9s}{'none bad':>9s}{'acc %':>7s}{'data omits':>11s}{'no shadda':>10s}"
    print(head)

    def pct(ok, bad):
        return 100 * ok / (ok + bad) if ok + bad else float("nan")

    for rule, st in sorted(stats.items(), key=lambda kv: -kv[1]["decided"]):
        print(f"{rule:26s}{st['decided']:8d}{st['mark_ok']:9d}{st['mark_wrong']:9d}"
              f"{pct(st['mark_ok'], st['mark_wrong']):7.1f}{st['none_ok']:9d}{st['none_wrong']:9d}"
              f"{pct(st['none_ok'], st['none_wrong']):7.1f}"
              f"{st['mark_unverified']:11d}{st['shadda_omitted']:10d}")
    print("\nreal disagreements, most frequent first (rule, word, predicted, data):")
    for key, cnt in mismatches.most_common(top_mismatches):
        print(f"  {cnt:6d}  {key}")
    by_rule = {}
    for (rule, word, pred, act), cnt in mismatches.items():
        by_rule.setdefault(rule, []).append((cnt, word, pred, act))
    print("\nper rule (top 6 each):")
    for rule, items in sorted(by_rule.items(), key=lambda kv: -sum(c for c, *_ in kv[1])):
        print(f"  {rule}")
        for cnt, word, pred, act in sorted(items, reverse=True)[:6]:
            print(f"    {cnt:5d}  {word}  {pred}  {act}")
    return stats


# ---------------------------------------------- rows for the ML model
# One row per shatr, four aligned columns:
#   text   : plain shatr (letters + single spaces), length N
#   known  : the same text with the marks the rules decided
#   state  : N characters, D = decided (copy it, including "takes no mark"),
#                          P = partial (the known marks are certain, more may be missing),
#                          U = unknown (the model predicts it)
#   target : the fully diacritized shatr (training only), with the rules' marks applied
STATE_CODE = {"done": "D", "partial": "P", "predict": "U"}


def _merge_known(known, target):
    """Rules win: keep the known shadda / vowel, fill whatever is missing from the target."""
    ks, kv = _parts(known)
    ts, tv = _parts(target)
    return (SHADDA if (ks or ts) else "") + (kv or tv)


def build_row(text, training=False):
    """
    text: a plain shatr (inference, e.g. ASR output) or a diacritized one (training=True).
    Returns dict(text, known, state) plus target and n_overrides when training,
    or None if the row cannot be built / aligned.
    """
    pred = prepare_shatr(text)
    plain = "".join(pred["letters"])
    if not plain.strip():
        return None
    row = {
        "text": plain,
        "known": render(pred),
        "state": "".join(STATE_CODE[st] for st in pred["state"]),
    }
    if training:
        letters, target_marks = split_marks(clean_text(text, keep_diacritics=True))
        if letters != pred["letters"]:
            return None
        out, overrides = [], 0
        for ch, tm, km, st in zip(letters, target_marks, pred["marks"], pred["state"]):
            if st == "predict":
                m = tm
            elif st == "partial":
                m = _merge_known(km, tm)
            else:
                m = km
            overrides += m != tm
            out.append(ch + m)
        row["target"] = "".join(out)
        row["n_overrides"] = overrides
    return row


def check_row(row):
    """Alignment checks: same length everywhere, known/target have the same letters as text."""
    text, state = row["text"], row["state"]
    if len(text) != len(state) or set(state) - set("DPU"):
        return False
    if "".join(split_marks(row["known"])[0]) != text:
        return False
    if "target" in row and "".join(split_marks(row["target"])[0]) != text:
        return False
    return True


def build_dataset(df, columns=("shatr_1", "shatr_2"), training=True):
    """Build the rows for every shatr in the given columns. Returns a DataFrame."""
    import pandas as pd

    cols = {k: [] for k in ("src_index", "half", "text", "known", "state", "target", "n_overrides")}
    skipped = 0
    for half, col in enumerate(columns, start=1):
        for src_index, text in zip(df.index, df[col]):
            row = build_row(text, training=training) if isinstance(text, str) else None
            if row is None or not check_row(row):
                skipped += 1
                continue
            cols["src_index"].append(src_index)
            cols["half"].append(half)
            for k in ("text", "known", "state"):
                cols[k].append(row[k])
            if training:
                cols["target"].append(row["target"])
                cols["n_overrides"].append(row["n_overrides"])
    if not training:
        del cols["target"], cols["n_overrides"]
    res = pd.DataFrame(cols)
    print(f"rows built: {len(res)}   skipped (empty / could not align): {skipped}")
    if training and len(res):
        n_letters = res["text"].str.len().sum()
        print(f"target positions changed to follow the rules: {res['n_overrides'].sum()} "
              f"of {n_letters} ({100 * res['n_overrides'].sum() / n_letters:.2f}%)")
    return res


def _main_build():
    import pandas as pd

    src = sys.argv[2] if len(sys.argv) > 2 else PARQUET_PATH
    dst = sys.argv[3] if len(sys.argv) > 3 else ML_OUTPUT_PATH
    print(f"reading {src} ...")
    df = pd.read_parquet(src, columns=["shatr_1", "shatr_2"])
    res = build_dataset(df, ("shatr_1", "shatr_2"), training=True)
    res.to_parquet(dst, index=False)
    print(f"written to {dst}")
    print(res.head(3).to_string())


def _main_eval():
    import pandas as pd

    pd.set_option("display.width", 250)
    # quick look at a few verses
    for demo in ["أَلا لَيْتَ الشَّبابَ يَعودُ يَوْمًا", "وَالليلُ إِذا سَجَى وَما وَدَّعَكَ رَبُّكَ"]:
        res = prepare_shatr(demo)
        print(render(res))
        print(list(zip(res["letters"], res["marks"], res["state"])), "\n")

    print("loading data ...")
    col = pd.read_parquet(PARQUET_PATH, columns=[TEXT_COLUMN])[TEXT_COLUMN]
    pool = col.sample(min(len(col), 200_000), random_state=0)
    good = pool[pool.apply(mark_ratio) >= 0.5].head(50_000)   # verses that are mostly diacritized
    print(f"evaluating on {len(good)} well-diacritized verses\n")
    evaluate(good.tolist())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        _main_build()
    else:
        _main_eval()