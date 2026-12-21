"""core/server.py: sessions are written to recordings/ only with TIRGUM_RECORD=1.

  ./venv/bin/python -m unittest test_record
"""
import os, sys, tempfile, types, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server  # noqa: E402


class FakePhrases:
    def __init__(self, *a, **k): self.pause, self.live = 0.8, types.SimpleNamespace(join=0.0)
    def audio(self, x): pass
    def finish(self): pass
    def set_other(self, *a): pass


class FakeLab:
    def __init__(self, *a, **k): pass
    def run(self, x): return x
    def stat(self): return None
    def close(self): pass


def session(rec_dir, record):
    models = types.SimpleNamespace(mt_name="bergamot", final_mt=None, final=None, rec=None, asr_lock=None,
                                   translator=None, lexicon=None)
    with mock.patch.object(server, "RECORD", record), mock.patch.object(server, "REC_DIR", rec_dir), \
            mock.patch.object(server, "MODELS", models), mock.patch.object(server.phrases, "Phrases", FakePhrases), \
            mock.patch.object(server.lab, "Lab", FakeLab):
        s = server.Session(1, "testphone", "call", send=None)
        s.audio(b"\x01\x00" * 1600)
        s.note(t="test")
        s.finish(); s.close()
    return s


class RecordTest(unittest.TestCase):
    def test_off_by_default_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            rec = os.path.join(d, "recordings")
            s = session(rec, False)
            self.assertFalse(os.path.exists(rec))
            self.assertEqual(s.samples, 1600)

    def test_on_writes_wav_and_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            rec = os.path.join(d, "recordings")
            session(rec, True)
            names = sorted(os.listdir(rec))
            self.assertEqual([n.rsplit(".", 1)[1] for n in names], ["jsonl", "wav"])


if __name__ == "__main__":
    unittest.main()
