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
