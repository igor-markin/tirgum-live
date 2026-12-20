"""A call's pause and the owner's names in Whisper's call prompt. Synthetic names only.

  ./venv/bin/python -m unittest test_call_timing
"""
import unittest

import append_live, final_asr, phrases


class Rec:
    def create_stream(self): return object()


class Timing(unittest.TestCase):
    def session(self, mode):
        return phrases.Phrases(Rec(), None, None, lambda e: None, lambda **d: None, mode=mode)

    def test_a_call_ends_its_phrases_sooner_than_a_meeting(self):
        call, meeting = self.session("call"), self.session("meeting")
        self.assertEqual((call.pause, call.live.join), (phrases.CALL_PAUSE_S, phrases.CALL_JOIN))
        self.assertEqual((meeting.pause, meeting.live.join), (phrases.PAUSE_S, append_live.SERVER_JOIN))

    def test_the_sound_lab_still_changes_them_for_one_session(self):
        p = self.session("call")
        self.assertEqual(p.set_timing(pause=2.0, join=1.5), (2.0, 1.5))
        self.assertEqual(self.session("call").pause, phrases.CALL_PAUSE_S)


class Names(unittest.TestCase):
    def test_names_open_the_call_prompt(self):
        self.assertEqual(final_asr.call_prompt("טקסט.", "דוד, רות"), "שלום דוד, רות. טקסט.")
        self.assertEqual(final_asr.call_prompt("", "דוד"), "שלום דוד.")

    def test_without_names_the_prompt_is_as_it_was(self):
        for names in ("", " , "): self.assertEqual(final_asr.call_prompt(final_asr.DEFAULT_PROMPT, names), final_asr.DEFAULT_PROMPT)


if __name__ == "__main__":
    unittest.main()
