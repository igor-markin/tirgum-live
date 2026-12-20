"""The terms of a meeting: names and words the owner expects there, so that they are heard and translated right.

The list is a text file (`TIRGUM_MEETING_TERMS`, default core/meeting-terms.txt, not in the repository), a term a line:
Hebrew, then «=» and its Russian when the translator should be told it; «#» starts a comment. It is read when a meeting's
session starts, so a change needs no restart. Calls do not use it.

A term goes to
- the recognizer as a hotword (`hotwords`): needs the model's word pieces, core/models/he-zipformer/bpe.vocab (README.md);
- the final translation as a reference translation, when it was said in the phrase (`pairs`).
Not to Whisper: with the terms as its prompt it lost the beginnings of phrases and whole phrases (20.12, two talks of
10 minutes: WER 21.0 -> 39.8 % and 8.0 -> 9.6 %).
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
SCORE = float(os.environ.get("TIRGUM_MEETING_TERMS_SCORE", "1.5"))      # the recognizer's bonus for a term's word piece; 3 made phrases up
MOST = 60                                                                # terms read
_HEBREW = re.compile(r"[א-ת]")


def path():
    return os.environ.get("TIRGUM_MEETING_TERMS") or os.path.join(HERE, "meeting-terms.txt")


def parse(text):
    """[(Hebrew, Russian or "")] in the list's order, each Hebrew once."""
    out = []; seen = set()
    for line in text.splitlines():
        he, _, ru = line.split("#", 1)[0].partition("=")
        he = " ".join(he.split()); ru = " ".join(ru.split())
        if not he or he in seen: continue
        seen.add(he); out.append((he, ru))
    return out[:MOST]


def load():
    try:
        with open(path(), encoding="utf-8") as f: return parse(f.read())
    except (OSError, UnicodeDecodeError):
        return []


def hotwords(terms, score=None):
    """The recognizer's hotwords (sherpa-onnx: «/» between terms, « :score» after each); it knows Hebrew letters only."""
    score = SCORE if score is None else score
    if score <= 0: return ""
    words = [" ".join(re.sub(r"[^א-ת ]", "", he.replace("-", " ")).split()) for he, _ in terms if _HEBREW.search(he)]
    return "/".join(f"{w} :{score}" for w in words if len(w) > 2)


def pairs(terms, text):
    """The terms with a Russian that were said in `text`, as (Hebrew, Russian)."""
    import terms as dictionary
    return dictionary.Vocabulary([t for t in terms if t[1]]).heard(text) if terms else []
