"""python test_invented.py: the meeting's speech margin and the made-up phrases (no models needed but the imports)."""
import unittest

import numpy as np

import invented, phrases, xl_worker


class Invented(unittest.TestCase):
    def test_dropped(self):                        # the hall's hum of 14.12
        self.assertEqual(invented.reason("תודה רבה.", "", 6.4), "empty")
        self.assertEqual(invented.reason("תודה רבה.", "איזה שופר.", 12.4), "unheard")
        self.assertEqual(invented.reason("הסיפור הזה תודה רבה.", "איזה... איזה...", 9.4), "unheard")
        self.assertEqual(invented.reason("תודה רבה", "תודה רבה", 3.6), "quiet")
        self.assertEqual(invented.reason("רבה.", None, 5.4), "quiet")

    def test_kept(self):
        self.assertEqual(invented.reason("תודה.", None, 17.9), "")                   # a real one of 17.12, too short for Whisper
        self.assertEqual(invented.reason("תודה רבה לכם", "תודה רבה לכם", 15.0), "")
        self.assertEqual(invented.reason("לקרוא תודה לך על מה שאמרת.", "לקרוא תודה לך על מה שאמרת.", 4.0), "")
        self.assertEqual(invented.reason("אז זה הכל להיום חברים תודה רבה", "זה הכל להיום", 9.0), "")
        self.assertEqual(invented.reason("האם זה הכל נכון?", "האם זה הכי נכון?", 3.0), "")

    def test_whisper_instead(self):                # made-up examples of what meetings give
        class Lex:
            def hebrew(self, text): return 0.25 if "נפקה" in text else 1.0
        get = lambda he, w, loud=6.0: invented.instead(he, w, w, loud, Lex())
        for he, w in (("רגע אחד, תודה.", "רגע אחד בבקשה."), ("תודה רבה.", "זה לא טוב?")): self.assertEqual(get(he, w), w)
        for w in ("", "כן.", "אה!", "א" + "ה" * 40, "איזה... איזה...", "אוקיי " * 30, "זה " + "ז" * 40,
                  "הבלומזית היא נפקה בלומזית."):
            self.assertEqual(get("תודה רבה.", w), "")
        self.assertEqual(get("תודה רבה", "תודה רבה"), "")                              # "quiet", not "unheard"
        self.assertEqual(get("האם זה הכל נכון?", "זה לא טוב?"), "")                    # not thanks: kept as it is


class HeardAgain(unittest.TestCase):
    """A card through Phrases._hear_again with a Whisper that hears «זה לא טוב?» where the zipformer wrote «תודה רבה.»."""

    def card(self, mode, whisper="זה לא טוב?", lang="he"):
        class Rec:
            def create_stream(self): return None
        class Whisper:
            min_speech, max_cer = 0.5, 0.5
            def hear(self, audio, draft, call=False): return {"text": whisper}
        class Card:
            id, start, reason, final_state = 1, 1.0, "silence", "same"
            def hebrew_text(self): return "תודה רבה."
            def russian_text(self): return "Большое спасибо."
            def last_end(self): return 2.0
        notes = []
        p = phrases.Phrases(Rec(), None, None, lambda e: None, lambda **d: notes.append(d), mode=mode, final=Whisper())
        p.buf = np.zeros(5 * 16000, np.float32); p.voiced_seconds = lambda a, b: 1.0; p.loudness = lambda a, b: 5.0
        p._translate_heard = lambda c, text: "Это нехорошо?"
        c = Card(); c.lang = lang; p._hear_again(c)
        return c, notes[-1]

    def test_shown_in_a_meeting(self):
        for lang in ("he", "other"):
            c, log = self.card("meeting", lang=lang)
            self.assertEqual((c.heard, c.refined, c.lang, log["used"], log["instead"]), ("זה לא טוב?", "Это нехорошо?", "he", True, True))
            self.assertEqual(invented.reason(c.heard, c.second, 5.0), "")               # so it goes out as a phrase

    def test_not_shown(self):
        self.assertIsNone(self.card("call")[0].heard)
        self.assertIsNone(self.card("meeting", "אה!")[0].heard)


class Margin(unittest.TestCase):
    def voiced(self, pz):
        t = np.arange(1600) / 16000
        tone = lambda db: (10 ** (db / 20) * 2 ** .5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        for _ in range(400): pz.step(tone(-40), 0.0)      # the floor settles
        return pz.step(tone(-35), 0.0)

    def test_five_db_over_the_hum(self):
        self.assertFalse(self.voiced(xl_worker.Pause()))                              # a call, as before
        self.assertTrue(self.voiced(xl_worker.Pause(phrases.MEETING_OVER_DB)))

    def test_mode(self):
        class Rec:
            def create_stream(self): return None
        make = lambda mode: phrases.Phrases(Rec(), None, None, lambda e: None, lambda **d: None, mode=mode)
        self.assertEqual(make("call").pz.over, 8.0)
        self.assertEqual(make("meeting").pz.over, 3.0)


if __name__ == "__main__": unittest.main()
