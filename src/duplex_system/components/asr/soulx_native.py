"""Expose SoulX service final ASR text already produced during state inference."""

from ...domain.messages import TranscriptEvent


class SoulXNativeTranscript:
    """Read the final ASR result already produced by the SoulX online service."""
    name = "soulx_native_asr"

    def __init__(self, semantic):
        self.semantic = semantic
        self._text = ""

    def accept_audio(self, frame):
        value = self.semantic.latest_text
        if value and value != self._text:
            self._text = value
            return (TranscriptEvent(value, True, self.name, frame.end_ms),)
        return ()

    def current_transcript(self):
        return self._text

    def reset(self):
        self._text = ""
        self.semantic.latest_text = ""

    def inject_transcript(self, *args, **kwargs):
        raise ValueError("SoulX text comes from native ASR; manual injection is disabled")
