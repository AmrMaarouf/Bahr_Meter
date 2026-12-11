"""
irab_analyzer.py -- 100% deterministic, high-precision (>95%) Arabic grammatical parsing
(إعراب بالقواعد فقط، بدون LLM) over plain Arabic poetry shatrs.

Only grammatical / syntactic rules empirically verified at >95% mark accuracy on
classical poetry (First_Phase/Amr/no_lookup_dataset.parquet) are applied here; any
ambiguous syntactic or internal diacritics remain 'predict' ('U') for the ML model.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ASR_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _ASR_DIR):
    if _p not in sys.path:
        sys.path.append(_p)

import rules

_PREP_WORDS = {"في", "من", "إلى", "الى", "على", "عن"}
_DEF_INVARIANT = {
    "الذي", "التي", "الذين", "اللذين", "اللتين", "اللاتي", "اللائي",
    "الآن", "الذى", "التى",
}
_PREF_IRAB_SKIP = {"للآن", "للقاء", "بالأمس", "كالذي", "كالتي", "كالذين", "كالآن"}
_END_INVARIANT_CHARS = {"ى", "ا", "ي", "و"}
_END_DUAL_PLURAL = ("ون", "ين", "ان")
_VERB_WEAK_OR_PRON_END = set("اويىةهكنم")

_MUDAF_GENITIVE_SPECS = {
    # word: ([(char_idx, mark, state_str), ...], irab_note)
    "كل": ([(0, rules.DAMMA, "done"), (1, rules.SHADDA + rules.KASRA, "done")], "اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "غير": ([(0, rules.FATHA, "partial"), (1, rules.SUKUN, "done"), (2, rules.KASRA, "partial")], "اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "دون": ([(0, rules.DAMMA, "done"), (2, rules.KASRA, "partial")], "اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "بعد": ([(0, rules.FATHA, "partial"), (1, rules.SUKUN, "done"), (2, rules.KASRA, "partial")], "اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "قبل": ([(0, rules.FATHA, "partial"), (1, rules.SUKUN, "done"), (2, rules.KASRA, "partial")], "اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "ذي": ([(0, rules.KASRA, "done")], "اسم مجرور من الأسماء الخمسة وعلامة جره الياء"),
    "بني": ([(0, rules.FATHA, "done"), (1, rules.KASRA, "done")], "اسم مجرور ملحق بجمع المذكر السالم وعلامة جره الياء"),
}

_PREF_MUDAF_WORDS = {
    "بكل": ([(0, rules.KASRA, "done"), (1, rules.DAMMA, "done"), (2, rules.SHADDA + rules.KASRA, "done")], "الباء حرف جر، كل: اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "لكل": ([(0, rules.KASRA, "done"), (1, rules.DAMMA, "done"), (2, rules.SHADDA + rules.KASRA, "done")], "اللام حرف جر، كل: اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "بغير": ([(0, rules.KASRA, "done"), (1, rules.FATHA, "partial"), (2, rules.SUKUN, "done"), (3, rules.KASRA, "partial")], "الباء حرف جر، غير: اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "لغير": ([(0, rules.KASRA, "done"), (1, rules.FATHA, "partial"), (2, rules.SUKUN, "done"), (3, rules.KASRA, "partial")], "اللام حرف جر، غير: اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "بدون": ([(0, rules.KASRA, "done"), (1, rules.DAMMA, "done"), (3, rules.KASRA, "partial")], "الباء حرف جر، دون: اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
    "لدون": ([(0, rules.KASRA, "done"), (1, rules.DAMMA, "done"), (3, rules.KASRA, "partial")], "اللام حرف جر، دون: اسم/مضاف مجرور وعلامة جره الكسرة الظاهرة"),
}
for _conj_ch, _conj_name in (("\u0648", "والواو"), ("\u0641", "والفاء")):
    for _bw, (_bspec, _bnote) in list(_PREF_MUDAF_WORDS.items()):
        _PREF_MUDAF_WORDS[_conj_ch + _bw] = (
            [(0, rules.FATHA, "done")] + [(idx + 1, mk, st) for idx, mk, st in _bspec],
            _bnote,
        )

_NASB_PARTICLES = {"لن", "ولن", "فلن", "كي", "لكي"}
_SOF_PARTICLES = {"سوف", "وسوف", "فسوف"}
_INNA_SISTERS = {"إن", "أن", "كأن", "لكن", "لعل", "ليت", "وإن", "وأن", "فإن", "ولعل", "وليت"}


def _is_declinable_def_noun(word, skip_fem_plural=False):
    if (
        not word.startswith(rules.ARTICLE)
        or len(word) < 4
        or word in _DEF_INVARIANT
        or word in rules.NOT_ARTICLE
    ):
        return False
    if word[-1] in _END_INVARIANT_CHARS or word.endswith(_END_DUAL_PLURAL):
        return False
    if skip_fem_plural and word.endswith("ات"):
        return False
    return True


def _is_sound_present_verb(word):
    return (
        len(word) >= 4
        and word[0] in ("ي", "ت", "ن", "أ")
        and word[-1] not in _VERB_WEAK_OR_PRON_END
        and not word.startswith(rules.ARTICLE)
    )


def apply_local_irab_rules(words):
    """High-precision deterministic local I'rab rules over plain token list.
    Returns (hits, word_notes) where:
      hits = [(word_index, char_index, mark, state_str, rule_name), ...]
      word_notes = {word_index: arabic_irab_explanation}
    Every rule here has been verified at >= 97.7% - 100% accuracy on classical poetry."""
    hits = []
    word_notes = {}
    n = len(words)
    if not n:
        return hits, word_notes

    def add_hit(wi, ci, mk, st, rname, note):
        hits.append((wi, ci, mk, st, rname))
        word_notes.setdefault(wi, note)

    # 1) Standalone preposition + definite declinable noun mid-shatr (~98.5%)
    for wi in range(max(n - 2, 0)):
        prep = words[wi]
        w = words[wi + 1]
        if prep in _PREP_WORDS and _is_declinable_def_noun(w):
            add_hit(
                wi + 1, len(w) - 1, rules.KASRA, "partial", "irab_prep_al_noun",
                f"اسم مجرور بحرف الجر «{prep}» وعلامة جره الكسرة الظاهرة",
            )

    # 2) Prefixed prepositions (بِالْـ / لِلْـ / كَالْـ + و/ف) mid-shatr (~98.9%-99.4%)
    for wi, w in enumerate(words[:-1]):
        if w in rules.FIXED_WORDS or w in rules.PREFIXED_NOT_ARTICLE or w in _PREF_IRAB_SKIP:
            continue
        if len(w) >= 5 and w[0] == rules.BEH_LETTER and _is_declinable_def_noun(w[1:]):
            add_hit(
                wi, len(w) - 1, rules.KASRA, "partial", "irab_pref_beh_al_noun",
                "الباء حرف جر، والاسم بعده مجرور وعلامة جره الكسرة الظاهرة",
            )
        elif len(w) >= 6 and w[:2] in ("\u0648\u0628", "\u0641\u0628") and _is_declinable_def_noun(w[2:]):
            add_hit(
                wi, len(w) - 1, rules.KASRA, "partial", "irab_pref_beh_al_noun",
                "الباء حرف جر، والاسم بعده مجرور وعلامة جره الكسرة الظاهرة",
            )
        elif (
            len(w) >= 4
            and w.startswith(rules.LAM_LAM)
            and w not in rules.LAM_NOT_ARTICLE
            and ("\u0627" + w[1:]) not in rules.FIXED_WORDS
            and w[-1] not in _END_INVARIANT_CHARS
            and not w.endswith(_END_DUAL_PLURAL)
        ):
            add_hit(
                wi, len(w) - 1, rules.KASRA, "partial", "irab_pref_lam_al_noun",
                "اللام حرف جر، والاسم بعده مجرور وعلامة جره الكسرة الظاهرة",
            )
        elif len(w) >= 5 and w[0] == "\u0643" and _is_declinable_def_noun(w[1:]):
            add_hit(
                wi, len(w) - 1, rules.KASRA, "partial", "irab_pref_kaf_al_noun",
                "الكاف حرف جر للتشبيه، والاسم بعده مجرور وعلامة جره الكسرة الظاهرة",
            )
        elif len(w) >= 6 and w[:2] in ("\u0648\u0643", "\u0641\u0643") and _is_declinable_def_noun(w[2:]):
            add_hit(
                wi, len(w) - 1, rules.KASRA, "partial", "irab_pref_kaf_al_noun",
                "الكاف حرف جر للتشبيه، والاسم بعده مجرور وعلامة جره الكسرة الظاهرة",
            )

    # 3) Preposition + known genitive mudaf (كل/غير/دون/بعد/قبل/ذي/بني) mid-shatr (~98.2%-100%)
    for wi in range(1, max(n - 1, 1)):
        if words[wi - 1] in _PREP_WORDS and words[wi] in _MUDAF_GENITIVE_SPECS:
            specs, note = _MUDAF_GENITIVE_SPECS[words[wi]]
            for ci, mk, st in specs:
                add_hit(wi, ci, mk, st, "irab_prep_genitive_mudaf", note)
    for wi, w in enumerate(words[:-1]):
        if w in _PREF_MUDAF_WORDS:
            specs, note = _PREF_MUDAF_WORDS[w]
            for ci, mk, st in specs:
                add_hit(wi, ci, mk, st, "irab_prep_genitive_mudaf", note)

    # 4) Subjunctive / future present verbs mid-shatr (~99.1%-100%)
    for wi in range(max(n - 2, 0)):
        part = words[wi]
        nw = words[wi + 1]
        if part in _NASB_PARTICLES and _is_sound_present_verb(nw):
            add_hit(
                wi + 1, len(nw) - 1, rules.FATHA, "partial", "irab_nasb_particle_verb",
                f"فعل مضارع منصوب بـ«{part}» وعلامة نصبه الفتحة الظاهرة",
            )
        elif part in _SOF_PARTICLES and _is_sound_present_verb(nw):
            add_hit(
                wi + 1, len(nw) - 1, rules.DAMMA, "partial", "irab_sawfa_present_verb",
                "فعل مضارع مرفوع لتجرده من الناصب والجازم وعلامة رفعه الضمة الظاهرة",
            )

    # 5) إن وأخواتها + definite declinable noun (no -ات) mid-shatr (~97.7%)
    for wi in range(max(n - 2, 0)):
        sister = words[wi]
        nw = words[wi + 1]
        if sister in _INNA_SISTERS and _is_declinable_def_noun(nw, skip_fem_plural=True):
            add_hit(
                wi + 1, len(nw) - 1, rules.FATHA, "partial", "irab_inna_sister_al_noun",
                f"اسم الحرف الناسخ «{sister}» منصوب وعلامة نصبه الفتحة الظاهرة",
            )

    return hits, word_notes


def prepare_shatr_with_irab(text):
    """Run rules.prepare_shatr + deterministic local grammatical I'rab rules."""
    out = rules.prepare_shatr(text)
    plain = "".join(out["letters"])
    words = [w for w in plain.split(" ") if w]
    offsets = []
    pos = 0
    for w in plain.split(" "):
        if w:
            offsets.append(pos)
        pos += len(w) + 1

    hits, word_notes = apply_local_irab_rules(words)
    for wi, ci, mark, st_target, rname in hits:
        gi = offsets[wi] + ci
        if out["state"][gi] == "predict":
            out["marks"][gi] = mark
            out["state"][gi] = st_target
            out["rules"][gi] = rname

    out["_word_notes"] = word_notes
    out["_words"] = words
    out["_offsets"] = offsets
    return out


def merge_irab_into_shatr(plain_shatr):
    """Build rule-based I'rab + diacritized ML row (100% deterministic, zero LLM)."""
    base = prepare_shatr_with_irab(plain_shatr)
    plain = "".join(base["letters"])
    words = base.pop("_words")
    offsets = base.pop("_offsets")
    word_notes = base.pop("_word_notes")

    words_info = []
    for wi, pw in enumerate(words):
        start = offsets[wi]
        end = start + len(pw)
        w_states = base["state"][start:end]
        w_rules = base["rules"][start:end]
        word_text = "".join(
            ch + (mk if st != "predict" else "")
            for ch, mk, st in zip(base["letters"][start:end], base["marks"][start:end], w_states)
        )
        has_syntax = any(r and r.startswith("irab_") for r in w_rules)
        all_done = all(st != "predict" for st in w_states)

        if has_syntax:
            src = "rules+irab_syntax"
            note = word_notes.get(wi, "إعراب نحوي بالقواعد")
        elif pw in rules.FIXED_WORDS:
            src = "rules"
            note = "لفظ/حرف مبني ثابت بالقواعد (>97%)"
        elif all_done:
            src = "rules"
            note = "محسوم بالكامل بالقواعد الصرفية (>96.5%)"
        elif any(st != "predict" for st in w_states):
            src = "rules+ML"
            note = "الأجزاء المؤكدة (>95%) بالقواعد، والباقي لموديل الـ ML"
        else:
            src = "ML"
            note = "يُترك لموديل التشكيل ML (عدم الجزم بأقل من 95%)"

        words_info.append({
            "plain": pw,
            "diacritized": word_text,
            "irab": note,
            "source": src,
        })

    rendered = rules.render(base)
    row = {
        "text": plain,
        "known": rendered,
        "state": "".join(rules.STATE_CODE[st] for st in base["state"]),
    }

    total_letters = sum(1 for ch in base["letters"] if rules.is_letter(ch))
    decided = sum(
        1 for ch, st in zip(base["letters"], base["state"])
        if rules.is_letter(ch) and st != "predict"
    )
    return {
        "diacritized": rendered,
        "row": row,
        "words": words_info,
        "stats": {
            "total_letters": total_letters,
            "rules_and_syntax_decided": decided,
            "total_decided": decided,
            "left_for_ml": total_letters - decided,
        },
    }


def analyze_bayt_irab(shatrs):
    """Analyze a verse's shatrs purely with deterministic morphological & syntactic rules."""
    plain_shatrs = [rules.strip_diacritics(s) for s in shatrs]
    shatr_results = [merge_irab_into_shatr(" ".join(ps.split())) for ps in plain_shatrs]
    return {
        "used_llm": False,
        "mode": "rules_only",
        "error": None,
        "shatrs": [r["diacritized"] for r in shatr_results],
        "rows": [r["row"] for r in shatr_results],
        "words_by_shatr": [r["words"] for r in shatr_results],
        "stats": {
            "total_letters": sum(r["stats"]["total_letters"] for r in shatr_results),
            "rules_and_syntax_decided": sum(r["stats"]["rules_and_syntax_decided"] for r in shatr_results),
            "total_decided": sum(r["stats"]["total_decided"] for r in shatr_results),
            "left_for_ml": sum(r["stats"]["left_for_ml"] for r in shatr_results),
        },
    }
