"""The terms of a meeting (meeting_terms.py): the list, the recognizer's hotwords, the translator's pairs, and calls without them."""
import os, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clause_mt, meeting_terms, phrases  # noqa: E402

LIST = """# the conference
פעמון = колокол
ראש עיר=мэр   # an office
סטארט-אפ = стартап
QRX = QRX
ארזים
פעמון = звонок
"""


class Terms(unittest.TestCase):
    def test_list(self):
        self.assertEqual(meeting_terms.parse(LIST), [("פעמון", "колокол"), ("ראש עיר", "мэр"), ("סטארט-אפ", "стартап"), ("QRX", "QRX"), ("ארזים", "")])
        self.assertEqual(meeting_terms.parse(""), [])

    def test_hotwords(self):                     # Hebrew letters only, and no QRX
        t = meeting_terms.parse(LIST)
        self.assertEqual(meeting_terms.hotwords(t, 1.5), "פעמון :1.5/ראש עיר :1.5/סטארט אפ :1.5/ארזים :1.5")
        self.assertEqual(meeting_terms.hotwords(t, 0), ""); self.assertEqual(meeting_terms.hotwords([], 1.5), "")

    def test_pairs(self):                        # with a prefix too; a term without a Russian is not one
        t = meeting_terms.parse(LIST)
        self.assertEqual(meeting_terms.pairs(t, "הפעמון של ארזים היה ראש עיר."), [("פעמון", "колокол"), ("ראש עיר", "мэр")])
        self.assertEqual(meeting_terms.pairs(t, "שלום לכולם"), []); self.assertEqual(meeting_terms.pairs([], "פעמון"), [])


class Session(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8"); f.write(LIST); f.close(); self.file = f.name
        self.was = os.environ.get("TIRGUM_MEETING_TERMS"); os.environ["TIRGUM_MEETING_TERMS"] = self.file

    def tearDown(self):
        os.unlink(self.file)
        if self.was is None: del os.environ["TIRGUM_MEETING_TERMS"]
        else: os.environ["TIRGUM_MEETING_TERMS"] = self.was

    def streams(self, mode, takes=True):
        made = []

        class Rec:
            takes_hotwords = takes
            def create_stream(self, **k): made.append(k)
        p = phrases.Phrases(Rec(), None, None, lambda e: None, lambda **d: None, mode=mode)
        return p, made

    def test_meeting(self):
        p, made = self.streams("meeting"); self.assertIn("פעמון", made[0]["hotwords"]); self.assertEqual(len(p.terms), 5)

    def test_call(self):
        p, made = self.streams("call"); self.assertEqual((made, p.terms), ([{}], []))

    def test_no_word_pieces(self):               # the translator still gets the terms
        p, made = self.streams("meeting", takes=False); self.assertEqual(made, [{}]); self.assertEqual(len(p.terms), 5)

    def test_no_list(self):
        os.environ["TIRGUM_MEETING_TERMS"] = self.file + ".none"
        p, made = self.streams("meeting"); self.assertEqual((made, p.terms), ([{}], []))


class Translation(unittest.TestCase):
    def test_before_the_dictionary(self):
        asked = []

        class Final:
            dead = ""
            def translate(self, he, terms=()): asked.append(list(terms)); return {"ru": "Колокол в Маккаби."}

        class Dictionary:
            def pairs(self, text): return [("פעמון", "бубенец"), ("מכבי", "Маккаби")]
            def mark(self, text): return text, []
        tr = clause_mt.Translator(lambda t, s, d: list(t), Dictionary(), "fake", final=Final())
        tr.final_submit("הפעמון של מכבי.", [("פעמון", "колокол")]).result(5)
        self.assertEqual(asked, [[("פעמון", "колокол"), ("מכבי", "Маккаби")]])


if __name__ == "__main__":
    unittest.main()
