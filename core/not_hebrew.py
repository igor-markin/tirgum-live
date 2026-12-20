"""Speech that is not Hebrew (Igor 20.12: «Всё, что не иврит, писать "не иврит"»).

The Hebrew recognizer writes Hebrew letters whatever it hears. On Russian, Arabic or English few of its words are real ones
and it is less sure of them: the share of real Hebrew words plus the mean log-probability of the tokens, below BELOW, for
MIN_WORDS words or more. Such a phrase is not translated and not heard again by Whisper as Hebrew; its Russian is TEXT. The
phone mode of the Android app has the same rule (live/Lexicon.kt).

Measured 20.12 (the threshold was chosen on the same data): 214 of 216 pieces of Russian speech (Common Voice, 6 s) found;
taken by mistake 7 of 505 Hebrew sentences and 3 of 162 Hebrew phrases of calls, all three a menu's button heard as other
words («אנא כי שוחט»). So in phrases.py Whisper still hears such a phrase, and a «press N» in its text makes it Hebrew again.
It replaced a second recognizer (Parakeet, about 700 MB) that wrote down what was said in Russian or English.

The word list (the most frequent Hebrew words, FrequencyWords by Hermit Dave, CC BY-SA 4.0) is Hebrew Live for Android's
assets/lex/he.txt, read from TIRGUM_LEX (default core/lex/, not in the repository: setup-translator.sh). Without it every
phrase is Hebrew.
"""
import os

import regex as re

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = "не иврит"
MIN_WORDS = 3
BELOW = -0.45
PREFIXES = "ובלמהשכ"
WORD = re.compile(r"[\p{L}\p{Nd}]+(?:['’][\p{L}]+)?")


class Lexicon:
    """The most frequent Hebrew words: what a real word is."""

    def __init__(self, words):
        self.words = words

    @staticmethod
    def load(folder=None):
        p = os.path.join(folder or os.environ.get("TIRGUM_LEX") or os.path.join(HERE, "lex"), "he.txt")
        if not os.path.isfile(p): return None
        with open(p, encoding="utf-8") as f: return Lexicon({l.strip().lower() for l in f if l.strip()})

    def known(self, word):
        w = word.lower()
        # Hebrew sticks ו ה ל ב מ ש כ to the front of a word
        return w in self.words or any(len(w) - i >= 2 and all(c in PREFIXES for c in w[:i]) and w[i:] in self.words for i in (1, 2))

    def hebrew(self, text):
        """The share of real Hebrew words (1 with none to judge; numbers are no words)."""
        ws = [w for w in WORD.findall(text) if not w.isdigit()]
        return sum(1 for w in ws if self.known(w)) / len(ws) if ws else 1.0

    def judge(self, text, log_prob):
        """Whether the recognizer's `text`, heard with this mean token log-probability, is not Hebrew."""
        return len(text.split()) >= MIN_WORDS and self.hebrew(text) + log_prob < BELOW
