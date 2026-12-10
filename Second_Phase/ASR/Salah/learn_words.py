"""
learn_words.py -- learn, from diacritized verses, which letters of which words ALWAYS carry the same mark.

    python learn_words.py         -> hold-out test (learn from 90% of the verses, measure on the other 10%),
                                     then, if SAVE_AFTER_TEST is True, learn from ALL verses and write
                                     learned_words.json next to rules.py. rules.py loads that file by itself
                                     (rule R4 "learned_word").
    python learn_words.py save    -> skip the test, only learn from ALL verses and write the JSON.

Per letter, not per word: in a word like كتاب the inner letters are always the same, but the last
letter changes with the grammar. A letter is decided only if the same mark appears in at least
MIN_AGREE of the word's occurrences, and the word was seen at least MIN_COUNT times.
Keep it in the same folder as rules.py and Grounding.py.
"""
import json
import sys
from collections import Counter

import pandas as pd

import rules
from rules import clean_text, strip_diacritics, split_marks, mark_ratio, compare

# ---------------------------------------------------------------- settings
SRC = r"/First_Phase/Amr/no_lookup_dataset.parquet"  # the clean diacritized verses
OUT = rules.LEARNED_PATH
MIN_COUNT = 10          # a word must appear at least this many times
MIN_AGREE = 0.99        # a letter's mark must be the same in at least this share of them
MIN_MARK_RATIO = 0.5    # only learn from shatrs that are mostly diacritized (same filter as rules.py eval)
TEST_FRACTION = 0.1
SAVE_AFTER_TEST = True  # True: after the hold-out test, also learn from ALL verses and write the JSON


def collect(texts):
    """-> (pos, n): pos[word] = one Counter of marks per letter, n[word] = how many times it was seen."""
    pos, n = {}, Counter()
    for t in texts:
        if not isinstance(t, str) or mark_ratio(t) < MIN_MARK_RATIO:
            continue
        letters, marks = split_marks(clean_text(t, keep_diacritics=True))
        if letters != list(strip_diacritics(t)):          # same alignment check as rules.evaluate
            continue
        cur_l, cur_m = [], []
        for ch, m in zip(letters + [" "], marks + [""]):     # the extra " " closes the last word
            if ch != " ":
                cur_l.append(ch)
                cur_m.append(m)
                continue
            if cur_l:
                w = "".join(cur_l)
                counters = pos.setdefault(w, [Counter() for _ in w])
                for c, mk in zip(counters, cur_m):
                    c[mk] += 1
                n[w] += 1
            cur_l, cur_m = [], []
    return pos, n


def pick(pos, n):
    """Keep only the letters whose mark is (almost) always the same."""
    learned = {}
    for w, counters in pos.items():
        if n[w] < MIN_COUNT:
            continue
        spec = []
        for c in counters:
            mark, k = c.most_common(1)[0]
            spec.append(mark if k / n[w] >= MIN_AGREE else None)
        # a word whose letters never carry any mark was probably just seen undiacritized: skip it
        if any(s for s in spec if s):
            learned[w] = spec
    return learned


def learn(texts):
    pos, n = collect(texts)
    return pick(pos, n)


def conflicts(learned):
    """Learned marks that contradict R1-R3 (a rule bug or noise in the data). Rules only, no learned words."""
    saved = dict(rules.LEARNED_WORDS)
    rules.LEARNED_WORDS.clear()
    bad = []
    for w, spec in learned.items():
        marks, state, rule = rules._decide_word(w)
        for i, s in enumerate(spec):
            if s is not None and state[i] != "predict" and compare(marks[i], s)[0] == "wrong":
                bad.append((rule[i], w, i, marks[i], s))
    rules.LEARNED_WORDS.update(saved)
    return bad


def show(w, spec):
    """Readable form for printing: letter + mark, '?' for unknown (marks are escaped as code points)."""
    return " ".join(ch + ("?" if s is None else "+" + "".join(f"U{ord(c):04X}" for c in s))
                    for ch, s in zip(w, spec))


def report(learned):
    letters = sum(len(s) for s in learned.values())
    decided = sum(x is not None for s in learned.values() for x in s)
    print(f"learned words: {len(learned)}   letters decided: {decided} / {letters}")
    bad = conflicts(learned)
    print(f"conflicts with rules R1-R3: {len(bad)}")
    for rule, w, i, rm, lm in bad[:15]:
        print(f"   {rule}  {w}  letter {i}  rule=U+{ord(rm[-1]):04X}  learned={'+'.join(f'U{ord(c):04X}' for c in lm)}")


def save_all(df):
    """Learn from ALL verses and write the JSON that rules.py loads."""
    learned = learn(pd.concat([df["shatr_1"], df["shatr_2"]]))
    print("\n--- final table (all verses) ---")
    report(learned)
    with open(OUT, "w", encoding="utf-8") as f:        # ensure_ascii keeps marks as \u escapes (safe to view)
        json.dump(learned, f)
    print("written to", OUT)


def main():
    df = pd.read_parquet(SRC, columns=["shatr_1", "shatr_2"]).reset_index(drop=True)

    if len(sys.argv) > 1 and sys.argv[1] == "save":        # save only, no test
        save_all(df)
        return

    test_df = df.sample(frac=TEST_FRACTION, random_state=0)        # split by verse
    train_df = df.drop(test_df.index)
    learned = learn(pd.concat([train_df["shatr_1"], train_df["shatr_2"]]))
    report(learned)

    rules.LEARNED_WORDS.clear()
    rules.LEARNED_WORDS.update(learned)                            # use only what the training part taught
    test = pd.concat([test_df["shatr_1"], test_df["shatr_2"]]).dropna()
    test = [t for t in test if mark_ratio(t) >= MIN_MARK_RATIO]
    print(f"\nevaluating on {len(test)} held-out shatrs (never used for learning)\n")
    rules.evaluate(test)

    if SAVE_AFTER_TEST:
        save_all(df)
        rules.load_learned()                                       # reload what was just written


if __name__ == "__main__":
    main()