"""Phrases the recognizers make up in a meeting where nobody speaks (T-711, 20.12): «תודה רבה» above all.

In a meeting speech counts from 3 dB over the noise floor, not 8 (phrases.MEETING_OVER_DB), so that a quiet hall is heard.
The price is the hum between talks: on 5 minutes of it the zipformer wrote 25 phrases, 13 of them with «תודה» or «רבה».
Whisper's second hearing (final_asr.py) tells most of them apart. A phrase is dropped when

- "empty": Whisper heard no words in its sound;
- "unheard": it is thanks and at most MAX_OTHER other words, and Whisper heard something without thanks;
- "quiet": it is nothing but thanks, in sound that hardly rises over the hum (below LOUD_DB).

Where Whisper heard something without thanks ("unheard"), its words are shown in place of the made-up thanks when they look
like a phrase (`instead`): in four meeting sessions of 20.12 they did in 10 of 26 (say «רגע אחד בבקשה» for «רגע תודה רבה»).
The rest is what Whisper writes into a hum: one letter or one word over and over, a lone word, words that do not exist.

Other made-up phrases stay: by sound and by Whisper they look like a far speaker's real ones.
"""
import re

import final_asr

THANKS = {"תודה", "רבה", "מאוד", "לכם", "לך"}
CORE = {"תודה", "רבה"}
MAX_OTHER = 3
LOUD_DB = 8.0                       # over the noise floor, the 90th percentile of the phrase's 100 ms chunks
REAL = .75                          # of Whisper's words must be real Hebrew ones (not_hebrew.Lexicon) to be shown
LETTER_RUN = re.compile(r"(\w)\1{3}")  # «אהההה», «זזזז»


def instead(he, whisper, heard, loud, lexicon=None):
    """Whisper's words to show instead of the phrase `he` that reason() calls "unheard", or "". `whisper`: all it heard in
    the phrase's sound; `heard`: the same without the neighbours' words (final_asr.trim)."""
    if reason(he, whisper, loud) != "unheard": return ""
    words = final_asr.norm(heard).split(); different = len(set(words))
    if different < 2 or 2 * different <= len(words) or LETTER_RUN.search(' '.join(words)): return ""
    if lexicon is not None and lexicon.hebrew(' '.join(words)) < REAL: return ""
    return heard


def reason(he, whisper, loud):
    """Why the phrase `he` is made up, or "". `whisper`: the second hearing, None when there was none (too little
    speech, no Whisper). `loud`: the phrase's level over the noise floor, dB."""
    words = final_asr.norm(he).split()
    if whisper is not None and not final_asr.norm(whisper): return "empty"
    if not CORE & set(words): return ""
    other = [w for w in words if w not in THANKS]
    if whisper is not None and len(other) <= MAX_OTHER and not CORE & set(final_asr.norm(whisper).split()): return "unheard"
    if not other and loud < LOUD_DB: return "quiet"
    return ""
