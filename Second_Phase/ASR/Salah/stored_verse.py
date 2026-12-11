"""
stored_verse.py -- on a lookup hit, take the verse from the dataset instead of the ASR text.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ASR_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _ASR_DIR):
    if _p not in sys.path:
        sys.path.append(_p)

from Grounding import strip_diacritics # to create the diacritic-free version of the stored shatrs.

CLOSE_SECOND = 5     # if a different verse in the dataset scored within 5 points of the winning verse, we add a warning flag.


def _text(x):
    return x if isinstance(x, str) else ""
    # returns x if it is a string, otherwise "".
    # This prevents crashes if shatr_1 or shatr_2 in the dataset is None or NaN.

def use_stored_verse(res):
    """
    Takes res (the dictionary returned by FuzzyLookup.find_verse).
    If found is False (score < 75, i.e., "possible" or "none") or rows is empty,
    it immediately returns None.
    """
    if not res.get("found") or not res.get("rows"):
        return None
    top = res["rows"][0]                              # rows are best first
    shatrs = [_text(top["shatr_1"]), _text(top["shatr_2"])]
    flags = []
    if not res["meter_unique"]:
        flags.append("meter_not_unique")              # the same verse sits in poems with different meters
    if res["n_matches"] > 1:
        flags.append("several_matches")               # the same verse text appears in several poems
    if res["score"] - res["second_score"] < CLOSE_SECOND:
        flags.append("close_second")                  # a different verse scored almost as high: be careful
    sources, seen = [], set()                         # which meter came from which poet (matters when meters differ)
    for r in res["rows"]:
        key = (r.get("poem_meter"), r.get("poet_name"))
        if key not in seen:
            seen.add(key)
            sources.append({"meter": key[0], "poet": key[1]})
    return {
        "shatrs": shatrs,
        "shatrs_plain": [strip_diacritics(s) for s in shatrs],
        "meters": res["meters"],
        "meter_unique": res["meter_unique"],
        "score": res["score"],
        "second_score": res["second_score"],
        "n_matches": res["n_matches"],
        "poet": top.get("poet_name"),
        "meter_sources": sources,                     # from the best rows only (res["rows"] holds at most 5)
        "sources_complete": len(res["rows"]) >= res["n_matches"],   # False: more matches than rows listed
        "flags": flags,
    }