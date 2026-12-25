"""Which language the current utterance is in, and the optional one-language lock."""

from __future__ import annotations

from collections import Counter

from .audio import SAMPLE_RATE
from .parse import (
    has_lexical_speech,
    infer_languages,
    language_plausible,
    merge_languages,
    resolve_language_name,
)

# Scripts the plausibility check cannot judge from the text alone.
_TRUST_TAG = {"Japanese", "Chinese", "Cantonese", "Korean", "Arabic", "Persian"}
_MIX_FAMILY = {"English", "Indonesian", "Malay"}


def shown_language(tagged: str, inferred: list[str]) -> str:
    """The language to show for a line: the model's tag, or both languages of a mix."""
    if tagged in _MIX_FAMILY:
        return merge_languages(inferred[:2]) or tagged
    return tagged or merge_languages(inferred[:1])


class LanguageMixin:
    """The part of StreamingAsr that votes on, shows and locks the language."""

    def _note_language(self, tagged: str, text: str) -> None:
        """Take in the language of one live decode."""
        st = self.state
        force = st.force_language
        if force:
            st.language = force
            st.language_status = "forced" if self.cfg.language else "locked"
        else:
            guessed = resolve_language_name(tagged)
            inferred = infer_languages(text, guessed)
            for name in inferred:
                if not name or name.lower() == "none":
                    continue
                if not language_plausible(name, text) and name not in _TRUST_TAG:
                    continue
                st.lid_votes.append(name)
                if name not in st.utterance_langs:
                    st.utterance_langs.append(name)
                self._remember_language(name)
            st.lid_rounds += 1
            if self.cfg.lid_lock and len(inferred) <= 1:
                self._maybe_lock_language()
            else:
                st.language = shown_language(guessed, inferred)
                st.language_status = (
                    "mix"
                    if len(inferred) > 1 or has_lexical_speech(st.unfixed or st.text)
                    else "guessing"
                )
        self._remember_language(st.language)

    def _maybe_lock_language(self) -> None:
        st = self.state
        if not st.lid_votes:
            st.language_status = "waiting"
            return
        # Official: after N open 2 s chunks, lock the language from the
        # longest-context decode (last vote). Confirm if the last two agree.
        audio_sec = st.audio_accum.size / float(SAMPLE_RATE)
        if st.lid_rounds < self.cfg.lid_confirm_chunks or audio_sec < self.cfg.lid_chunk_sec:
            st.language_status = "confirming"
            return
        last = st.lid_votes[-1]
        if last == "English" and audio_sec < 2.0:
            st.language_status = "confirming"
            return
        if len(st.lid_votes) >= 2 and st.lid_votes[-1] != st.lid_votes[-2]:
            st.language_status = "confirming"
            return
        majority, n = Counter(st.lid_votes).most_common(1)[0]
        chosen = majority if n >= 2 else last
        st.locked_language = chosen
        st.language = chosen
        st.language_status = "locked"

    def _remember_language(self, lang: str) -> None:
        lang = (lang or "").strip()
        if lang and lang.lower() != "none" and lang not in self.state.languages_seen:
            self.state.languages_seen.append(lang)
