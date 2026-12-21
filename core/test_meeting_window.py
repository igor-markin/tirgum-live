"""Whisper's sound for a meeting's phrase (phrases.MEETING_WINDOW): longer than the phrase, and only its own words are taken."""
import os, sys, unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phrases  # noqa: E402


class Window(unittest.TestCase):
    def card(self, mode, start=15.0, lost=False):
        class Rec:
            def create_stream(self): return None

        class Whisper:
            min_speech, max_cer = 0.5, 0.5
            def hear(self, audio, draft, call=False):
                self.seconds, self.draft = len(audio) / 16000, draft
                t = self.seconds - 2.3                                      # the phrase is the last 2 s of the sound
                before = [[" אתמול", t - 3, t - 2.5], [" בערב.", t - 2.4, t - 2]] if self.seconds > 5 else []
                if before and lost: return {"text": "אתמול בערב.", "words": before}
                ws = before + [[" הלכנו", t + .1, t + .6], [" לשם", t + .7, t + 1.2], [" ברגל.", t + 1.3, t + 1.9]]
                return {"text": "".join(w[0] for w in ws).strip(), "words": ws}

        class Card:
            id, reason, lang, final_state = 2, "silence", "he", "same"
            def hebrew_text(self): return "הלכנו לשם ברכב."
            def russian_text(self): return "Мы поехали туда на машине."
            def last_end(self): return self.start + 2.0
        notes = []; w = Whisper()
        p = phrases.Phrases(Rec(), None, None, lambda e: None, lambda **d: notes.append(d), mode=mode, final=w)
        p.buf = np.zeros(30 * 16000, np.float32); p.voiced_seconds = lambda a, b: 1.5
        p._translate_heard = lambda c, text: "Мы пошли туда пешком."
        c = Card(); c.start = start; p.card_ends[1] = start - 2; p.card_texts[1] = "אתמול בערב."
        p._hear_again(c)
        return c, w, notes[-1]

    def test_meeting(self):
        c, w, log = self.card("meeting")
        self.assertAlmostEqual(w.seconds, phrases.MEETING_WINDOW, 1)
        self.assertEqual((c.heard, c.second), ("הלכנו לשם ברגל.",) * 2)      # not the phrase before it
        self.assertEqual(w.draft, "אתמול בערב. הלכנו לשם ברכב."); self.assertTrue(log["used"])

    def test_start_of_the_session(self):
        c, w, _ = self.card("meeting", start=3.0)
        self.assertAlmostEqual(w.seconds, 5.3, 1); self.assertEqual(c.heard, "הלכנו לשם ברגל.")

    def test_lost_in_the_longer_sound(self):                                # then the phrase alone is heard
        c, w, log = self.card("meeting", lost=True)
        self.assertLess(w.seconds, 4); self.assertEqual(c.heard, "הלכנו לשם ברגל."); self.assertTrue(log["alone"])

    def test_call_hears_the_phrase_alone(self):
        c, w, log = self.card("call")
        self.assertLess(w.seconds, 4); self.assertEqual(w.draft, "הלכנו לשם ברכב."); self.assertNotIn("window_s", log)


if __name__ == "__main__":
    unittest.main()
