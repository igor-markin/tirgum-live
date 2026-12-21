"""Speech that is not Hebrew. Synthetic text only.

  ./venv/bin/python -m unittest test_not_hebrew
"""
import types, unittest

import numpy as np

import append_live, not_hebrew, phrases
from clause_mt import Result

LEX = not_hebrew.Lexicon({"שלום", "רב", "אנא", "הקישו", "תודה", "רבה", "לך"})
NOISE = ["אבג", "דהו", "זחט", "יכל."]


class Judge(unittest.TestCase):
    def test_words_and_confidence(self):
        self.assertTrue(LEX.judge("אבג דהו זחט", -.6))            # no real word, unsure
        self.assertFalse(LEX.judge("אבג דהו זחט", -.2))           # rare words, heard surely (names)
        self.assertFalse(LEX.judge("שלום רב לך", -.9))            # real words, unsure (a bad line)
        self.assertFalse(LEX.judge("אבג דהו", -.9))               # too short to tell

    def test_prefixes_and_numbers(self):
        self.assertEqual(LEX.hebrew("לשלום 12"), 1.0)
        self.assertEqual(LEX.hebrew("אבג שלום"), .5)


class Mt:
    def __init__(self): self.calls = []
    def generate(self, text, *a, **k):
        self.calls.append(text); return Result(["перевод"], "end", ".", 1)


class Cards(unittest.TestCase):
    def live(self, words, lp, lexicon=LEX):
        mt = Mt(); now = [0.0]; got = {}
        live = append_live.AppendLive(mt, lambda c: got.__setitem__(c.id, c), lambda: now[0])
        live.lexicon = lexicon
        toks = [" " + w for w in words]
        for k in range(1, len(toks) + 1):
            now[0] = k * .5
            live.collect(toks[:k], [i * .5 for i in range(k)], 0.0, True, log_probs=[lp] * k); live.tick()
        live.collect(toks, [i * .5 for i in range(len(toks))], 0.0, True, final=True, reason="stopped", log_probs=[lp] * len(toks))
        live.finish("stopped")
        return list(got.values()), mt

    def test_not_hebrew_is_not_translated(self):
        cards, mt = self.live(NOISE, -.9)
        self.assertEqual([c.russian_text() for c in cards], ["не иврит"])
        self.assertEqual(cards[0].final_state, "not_hebrew"); self.assertTrue(cards[0].settled)
        self.assertFalse([t for t in mt.calls if len(t.split()) >= 3])

    def test_hebrew_as_before(self):
        cards, mt = self.live(["שלום", "רב", "לך."], -.9)
        self.assertNotEqual(cards[0].russian_text(), "не иврит"); self.assertTrue(mt.calls)

    def test_press_is_hebrew(self):
        cards, _ = self.live(["אבג", "דהו", "הקישו", "3."], -.9)
        self.assertNotEqual(cards[0].russian_text(), "не иврит")

    def test_no_word_list(self):
        cards, _ = self.live(NOISE, -.9, lexicon=None)
        self.assertNotEqual(cards[0].russian_text(), "не иврит")


class WhisperHearsAButton(unittest.TestCase):
    def again(self, heard):
        me = types.SimpleNamespace(
            final=types.SimpleNamespace(min_speech=.1, max_cer=.5, hear=lambda *a, **k: {"text": heard}), mode="call",
            card_ends={}, card_texts={}, note=lambda **k: None, voiced_seconds=lambda a, b: 2.0,
            _span_audio=lambda c: (0.0, 2.0, np.zeros(32000, np.float32)), _translate_heard=lambda c, t: "Нажмите 8.")
        c = append_live.Card(1, 0.0); c.words = [append_live.Word(w, i * .5) for i, w in enumerate(NOISE)]
        c.lang = "other"; c.refined = not_hebrew.TEXT; c.final_state = "not_hebrew"; c.closed = True
        me._whisper = lambda *a: phrases.Phrases._whisper(me, *a)
        phrases.Phrases._hear_again(me, c)
        return c

    def test_button(self):
        c = self.again("אנא הקישו 8.")
        self.assertEqual((c.lang, c.russian_text(), c.heard, c.final_state), ("he", "Нажмите 8.", "אנא הקישו 8.", "replaced"))

    def test_no_button(self):
        c = self.again("תודה רבה לך.")
        self.assertEqual((c.russian_text(), c.heard), ("не иврит", None))


if __name__ == "__main__":
    unittest.main()
