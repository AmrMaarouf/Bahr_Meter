"""Comprehensive tests for arudi.py and its 1/0 sequence output."""

import pytest

try:
    from .arudi import to_arudi
    from .sequence import shatr_to_sequence, shatr_to_word_bits
except ImportError:
    from arudi import to_arudi
    from sequence import shatr_to_sequence, shatr_to_word_bits


def compact(shatr, **kwargs):
    """Run to_arudi and strip spaces so we compare the exact pronounced string."""
    return to_arudi(shatr, **kwargs).replace(" ", "")


# ---------------------------------------------------------------- 1. word-internal rules

@pytest.mark.parametrize("shatr, expected", [
    # Shadda
    ("حَقَّ", "حَقْقَ"),
    ("مَدَّ", "مَدْدَ"),
    ("رَبِّ", "رَبْبِ"),
    # Tanween (and silent alef after fathatan)
    ("كِتَابٌ", "كِتَابُنْ"),
    ("رَجُلٍ", "رَجُلِنْ"),
    ("كِتَابًا", "كِتَابَنْ"),
    ("كِتَاباً", "كِتَابَنْ"),
    ("هُدًى", "هُدَنْ"),
    ("عَصًا", "عَصَنْ"),
    # Madda (آ -> أَا)
    ("آمَنَ", "أَامَنَ"),
    ("آهٍ", "أَاهِنْ"),
    ("قُرْآنٌ", "قُرْأَانُنْ"),
    # Ta marbuta (ت when voweled, ه at pause)
    ("رَحْمَةُ", "رَحْمَتُ"),
    ("رَحْمَةٌ", "رَحْمَتُنْ"),
    ("بِنَةْ", "بِنَهْ"),
    # Alef maqsura and dagger alef
    ("عَلَى", "عَلَا"),
    ("عَلَىٰ", "عَلَا"),
    ("هَٰذَا", "هَاذَا"),
    ("لَٰكِنْ", "لَاكِنْ"),
    # Silent alef after waw al-jama'a
    ("كَتَبُوا", "كَتَبُو"),
    ("قُوا", "قُو"),
    ("رَأَوْا", "رَأَوْ"),
    # Hidden long vowels (base, prefixes, article, suffixes)
    ("هَذَا", "هَاذَا"),
    ("بِهَذَا", "بِهَاذَا"),
    ("أَهَذَا", "أَهَاذَا"),
    ("هَؤُلَاءِ", "هَاؤُلَاءِ"),
    ("ذَلِكَ", "ذَالِكَ"),
    ("كَذَلِكَ", "كَذَالِكَ"),
    ("ذَلِكُنَّ", "ذَالِكُنْنَ"),
    ("لَكِنْ", "لَاكِنْ"),
    ("وَلَكِنَّهَا", "وَلَاكِنْنَهَا"),
    ("اللَّهُ", "أَلْلَاهُ"),
    ("وَاللَّهِ", "وَلْلَاهِ"),
    ("بِاللَّهِ", "بِلْلَاهِ"),
    ("تَاللَّهِ", "تَلْلَاهِ"),
    ("لِلَّهِ", "لِلْلَاهِ"),
    ("اللَّهُمَّ", "أَلْلَاهُمْمَ"),
    ("إِلَهٌ", "إِلَاهُنْ"),
    ("الإِلَهِ", "أَلْإِلَاهِ"),
    ("إِلَهِي", "إِلَاهِي"),
    ("رَحْمَنُ", "رَحْمَانُ"),
    ("الرَّحْمَنِ", "أَرْرَحْمَانِ"),
    ("لِلرَّحْمَنِ", "لِرْرَحْمَانِ"),
    ("دَاوُدُ", "دَاوُودُ"),
    ("طَاوُسُ", "طَاوُوسُ"),
    ("السَّمَوَاتِ", "أَسْسَمَاوَاتِ"),
    # Silent letters (عمرو، أولئك، أولو، مائة)
    ("عَمْرُو", "عَمْرُ"),
    ("عَمْرٌو", "عَمْرُنْ"),
    ("عَمْرٍو", "عَمْرِنْ"),
    ("عَمْرًا", "عَمْرَنْ"),
    ("عُمَرُ", "عُمَرُ"),
    ("أُولَئِكَ", "أُلَائِكَ"),
    ("أُولُو", "أُلُو"),
    ("أُولِي", "أُلِي"),
    ("أُولَاتُ", "أُلَاتُ"),
    ("مِائَةُ", "مِئَتُ"),
    ("مِائَتَانِ", "مِئَتَانِ"),
])
def test_word_internal_rules(shatr, expected):
    assert compact(shatr, end=False) == expected


# ---------------------------------------------------------------- 2. article, sun/moon letters, prefixes

@pytest.mark.parametrize("shatr, expected", [
    ("الْقَمَرُ", "أَلْقَمَرُو"),
    ("الشَّمْسُ", "أَشْشَمْسُو"),
    ("الشَمْسُ", "أَشْشَمْسُو"),
    ("الْشَارَةِ", "أَشْشَارَتِي"),
    ("وَالشَّمْسُ", "وَشْشَمْسُو"),
    ("بِالْقَمَرِ", "بِلْقَمَرِي"),
    ("بِالشَّمْسِ", "بِشْشَمْسِي"),
    ("لِلْقَمَرِ", "لِلْقَمَرِي"),
    ("لِلشَّمْسِ", "لِشْشَمْسِي"),
    ("وَلِلشَّمْسِ", "وَلِشْشَمْسِي"),
    ("فَلِلنَّاسِ", "فَلِنْنَاسِي"),
    ("وَلِلَّهِ", "وَلِلْلَاهِي"),
    ("الَّذِي", "أَلْلَذِي"),
    ("الْذِي", "أَلْلَذِي"),
    ("وَالَّذِي", "وَلْلَذِي"),
    ("لِلَّذِي", "لِلْلَذِي"),
    ("الَّتِي", "أَلْلَتِي"),
    ("الَّذِينَ", "أَلْلَذِينَا"),
    # Prefixes before non-article wasl
    ("فَاسْتَمِعْ", "فَسْتَمِعْ"),
    ("وَابْنُ", "وَبْنُو"),
    ("بِاسْمِ", "بِسْمِي"),
    ("وَاتَّقُوا", "وَتْتَقُو"),
    ("أَاسْتَغْفَرْتَ", "أَسْتَغْفَرْتَا"),
    # Real long alef after a letter that looks like a prefix must stay
    ("فَالِقُ", "فَالِقُو"),
    ("كَافَّةُ", "كَافْفَتُو"),
    ("بَالِغٌ", "بَالِغُو"),
])
def test_article_and_prefixes(shatr, expected):
    assert compact(shatr) == expected


# ---------------------------------------------------------------- 3. hamzat al-wasl (start & mid-shatr)

@pytest.mark.parametrize("shatr, expected", [
    # Start of shatr: أَ (article), أُ (3rd letter damma verb), إِ (other / wasl nouns)
    ("الْكِتَابُ", "أَلْكِتَابُو"),
    ("اكْتُبْ", "أُكْتُبْ"),
    ("انْظُرْ", "أُنْظُرْ"),
    ("اسْتُشْهِدَ", "أُسْتُشْهِدَا"),
    ("اسْتَغْفِرْ", "إِسْتَغْفِرْ"),
    ("ابْنُ", "إِبْنُو"),
    ("اسْمُ", "إِسْمُو"),
    ("امْرُؤٌ", "إِمْرُؤُو"),
    # Mid-shatr wasl after madd letter (shortening)
    ("فِي الْبَيْتِ", "فِلْبَيْتِي"),
    ("فِي الدَّارِ", "فِدْدَارِي"),
    ("عَلَى الأَرْضِ", "عَلَلْأَرْضِي"),
    ("إِذَا الشَّعْبُ", "إِذَشْشَعْبُو"),
    ("ذُو الْفَضْلِ", "ذُلْفَضْلِي"),
    ("أَضَاعُوا النَّشْرَ", "أَضَاعُنْنَشْرَا"),
    # Mid-shatr wasl after sakin (vowel insertion)
    ("قَدْ اسْتَيْقَظَ", "قَدِسْتَيْقَظَا"),
    ("قَالَتْ امْرَأَةٌ", "قَالَتِمْرَأَتُو"),
    ("مِنْ الْقَوْمِ", "مِنَلْقَوْمِي"),
    ("وَمِنْ الشَّمْسِ", "وَمِنَشْشَمْسِي"),
    ("مَنْ الْفَتَى", "مَنِلْفَتَا"),
    ("عَنْ الْقَوْمِ", "عَنِلْقَوْمِي"),
    ("مُذْ الْيَوْمِ", "مُذُلْيَوْمِي"),
    ("عَلَيْكُمْ السَّلَامُ", "عَلَيْكُمُسْسَلَامُو"),
    ("عَلَيْكُمُ السَّلَامُ", "عَلَيْكُمُسْسَلَامُو"),
    ("رَأَوْا الْقَمَرَ", "رَأَوُلْقَمَرَا"),
])
def test_hamzat_al_wasl(shatr, expected):
    assert compact(shatr) == expected


# ---------------------------------------------------------------- 4. ishba' & switches

def test_pronoun_ha_ishba():
    assert compact("لَهُ عِلْمٌ", end=False) == "لَهُوعِلْمُنْ"
    assert compact("بِهِ قَلْبٌ", end=False) == "بِهِيقَلْبُنْ"
    assert compact("هَذِهِ قَصِيدَةٌ", end=False) == "هَاذِهِيقَصِيدَتُنْ"
    # Not lengthened after sukun/madd, before wasl, or for root ha
    assert compact("عَنْهُ قَالَ", end=False) == "عَنْهُقَالَ"
    assert compact("فِيهِ قَالَ", end=False) == "فِيهِقَالَ"
    assert compact("لَهُ الْفَضْلُ", end=False) == "لَهُلْفَضْلُ"
    assert compact("هَذِهِ الدَّارُ", end=False) == "هَاذِهِدْدَارُ"
    assert compact("أَكَلْتُ الْفَوَاكِهَ لَذِيذَةً", end=False) == "أَكَلْتُلْفَوَاكِهَلَذِيذَتَنْ"
    assert compact("يُشْبِهُ قَمَرًا", end=False) == "يُشْبِهُقَمَرَنْ"
    assert compact("عَبْدِ الإِلَهِ وَالْحَسَنِ", end=False) == "عَبْدِلْإِلَاهِوَلْحَسَنِ"
    # Switch off
    assert compact("لَهُ عِلْمٌ", ha=False, end=False) == "لَهُعِلْمُنْ"


def test_mim_jam_ishba():
    assert compact("عَلَيْكُمُ سَلَامٌ", end=False) == "عَلَيْكُمُوسَلَامُنْ"
    assert compact("عَلَيْكُمُ سَلَامٌ", mim=False, end=False) == "عَلَيْكُمُسَلَامُنْ"
    assert compact("عَلَيْكُمُ السَّلَامُ", end=False) == "عَلَيْكُمُسْسَلَامُ"


def test_end_ishba():
    assert compact("قِفَا نَبْكِ") == "قِفَانَبْكِي"
    assert compact("قِفَا نَبْكِ", end=False) == "قِفَانَبْكِ"
    assert compact("قَالَ الرَّجُلُ") == "قَالَرْرَجُلُو"
    assert compact("قَالَ الرَّجُلَ") == "قَالَرْرَجُلَا"
    assert compact("مَنْزِلٍ") == "مَنْزِلِي"
    assert compact("سَلَامًا") == "سَلَامَا"
    assert compact("لَمْ يَقُلْ") == "لَمْيَقُلْ"


def test_ana_switch():
    assert compact("أَنَا شَاعِرٌ", end=False) == "أَنَاشَاعِرُنْ"
    assert compact("أَنَا شَاعِرٌ", ana=True, end=False) == "أَنَشَاعِرُنْ"
    assert compact("وَأَنَا شَاعِرٌ", ana=True, end=False) == "وَأَنَشَاعِرُنْ"
    # At end of shatr, أنا keeps its alef even with ana=True
    assert compact("مَنْ أَنَا", ana=True, end=False) == "مَنْأَنَا"


# ---------------------------------------------------------------- 5. clean-up, implicit marks, sequences

def test_cleanup_and_implicit_marks():
    assert compact("ٱلشَّمْسُ، طَالِعَةٌ!") == "أَشْشَمْسُطَالِعَتُو"
    assert compact("الشَّـــمْسُ") == "أَشْشَمْسُو"
    assert compact("عَلى", end=False) == "عَلَا"
    assert compact("فِى الْبَيْتِ") == "فِلْبَيْتِي"
    assert compact("حَتّى", end=False) == "حَتْتَا"
    assert compact("فِيِ الْبَيْتِ") == "فِلْبَيْتِي"
    assert compact("وَأَجَلّ") == "وَأَجَلْ"
    assert to_arudi("") == ""
    assert to_arudi("   ...  ") == ""


@pytest.mark.parametrize("shatr, expected_seq", [
    # Famous classical verses (Taweel: فعولن مفاعيلن فعولن مفاعلن / مفاعي)
    ("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "11010110101011010110110"),
    ("بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ", "1101011010101101110110"),
    # Kamil (متفاعلن × 3)
    ("أَرَقٌ عَلَى أَرَقٍ وَمِثْلِيَ يَأْرَقُ", "111011011101101110110"),
])
def test_classical_verse_sequences(shatr, expected_seq):
    assert shatr_to_sequence(shatr) == expected_seq


def test_la_fatha_fix_and_word_bits():
    assert compact("وَلَا تَكُنْ", end=False) == "وَلَاتَكُنْ"
    assert compact("وَ لاَ تَكُنْ", end=False) == "وَلَاتَكُنْ"
    wb = shatr_to_word_bits("وُلِدَ الْهُدَى فَالْكَائِنَاتُ ضِيَاءُ")
    assert [w for w, _ in wb] == ["ولد", "الهدى", "فالكائنات", "ضياء"]
    assert "".join(b for _, b in wb) == shatr_to_sequence("وُلِدَ الْهُدَى فَالْكَائِنَاتُ ضِيَاءُ")
