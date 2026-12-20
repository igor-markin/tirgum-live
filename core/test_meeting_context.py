"""The phrase before this one as context for a meeting's final translation (phrases.MEETING_CONTEXT, final_mt.prompt_of)."""
import concurrent.futures, os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_mt, phrases  # noqa: E402


class Rec:
    def create_stream(self): return None


class Tr:
    """A final translator that answers when told to."""
    def __init__(self): self.asked = []
    def final_submit(self, he, before=()):
        f = concurrent.futures.Future(); self.asked.append((he, list(before), f)); return f


class Card:
    closed = settled = True; sent_final = False; reason, lang, final_state = "silence", "he", "same"
    def __init__(self, i, he, start): self.id, self.he, self.start, self.refined = i, he, start, "черновик перевода"
    def hebrew_text(self): return self.he
    def russian_text(self): return self.refined
    def last_end(self): return self.start + 2.0


class Context(unittest.TestCase):
    def setUp(self): self.was, phrases.MEETING_CONTEXT = phrases.MEETING_CONTEXT, 1      # off by default
    def tearDown(self): phrases.MEETING_CONTEXT = self.was

    def test_off(self):
        phrases.MEETING_CONTEXT = 0; p, tr = self.phrases()
        self.say(p, 1, "אתמול בערב ירד גשם.", 1.0); self.say(p, 2, "הוא היה חזק מאוד.", 4.0)
        self.assertEqual([a[1] for a in tr.asked], [[], []])

    def phrases(self, mode="meeting"):
        tr = Tr(); p = phrases.Phrases(Rec(), None, tr, lambda e: None, lambda **d: None, mode=mode)
        p.voiced_seconds = lambda a, b: 2.0; p.loudness = lambda a, b: 20.0; p.wall_at = lambda t: t; p._voice = lambda c: None
        p._send_partial = lambda: None
        def take(c, he, fut, late): c.refined = fut.result()["ru"]
        p._take_mt = take
        return p, tr

    def say(self, p, i, he, start):
        c = Card(i, he, start); p._on_card(c); return c

    def test_hebrew_and_its_russian(self):
        p, tr = self.phrases()
        self.say(p, 1, "אתמול בערב ירד גשם.", 1.0); tr.asked[0][2].set_result({"ru": "Вчера вечером шёл дождь."}); p._poll_mt()
        self.say(p, 2, "הוא היה חזק מאוד.", 4.0)
        self.assertEqual([a[1] for a in tr.asked], [[], [("אתמול בערב ירד גשם.", "Вчера вечером шёл дождь.")]])

    def test_still_being_translated(self):               # the draft's Russian is not shown to the model
        p, tr = self.phrases()
        self.say(p, 1, "אתמול בערב ירד גשם.", 1.0); self.say(p, 2, "הוא היה חזק מאוד.", 4.0)
        self.assertEqual(tr.asked[1][1], [("אתמול בערב ירד גשם.", "")])

    def test_long_ago_and_calls(self):
        p, tr = self.phrases()
        self.say(p, 1, "אתמול בערב ירד גשם.", 1.0); self.say(p, 2, "הוא היה חזק מאוד.", 60.0)
        self.assertEqual(tr.asked[1][1], [])
        p, tr = self.phrases("call")
        self.say(p, 1, "אתמול בערב ירד גשם.", 1.0); self.say(p, 2, "הוא היה חזק מאוד.", 4.0)
        self.assertEqual(tr.asked[1][1], [])

    def test_made_up_thanks_is_no_context(self):
        p, tr = self.phrases()
        p.loudness = lambda a, b: 2.0
        self.say(p, 1, "תודה רבה.", 1.0); tr.asked[0][2].set_result({"ru": "Большое спасибо."}); p._poll_mt()
        self.say(p, 2, "הוא היה חזק מאוד.", 4.0)
        self.assertEqual(tr.asked[1][1], [])

    def test_prompt(self):
        plain = final_mt.prompt_of("שלום")
        self.assertEqual(final_mt.prompt_of("שלום", (), []), plain)
        text = final_mt.prompt_of("שלום", (), [("בוקר טוב", "Доброе утро")])
        self.assertIn("בוקר טוב = Доброе утро", text); self.assertTrue(text.endswith(plain))


if __name__ == "__main__":
    unittest.main()
