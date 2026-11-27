"""Split completed assistant text into ordered TTS segments."""

from typing import List
from uuid import uuid4

from ..domain.messages import SpeakableText


class TextSegmenter:
    """Create stable ordered text segments from a completed assistant answer."""
    def __init__(self, max_characters: int = 80) -> None:
        self.max_characters = max(8, max_characters)

    def split(self, text: str, response_id: str) -> List[SpeakableText]:
        value = text.strip()
        if not value:
            return []
        segments = []
        start = 0
        punctuation = set("。！？!?；;\n")
        for index, character in enumerate(value):
            length = index - start + 1
            if character in punctuation or length >= self.max_characters:
                part = value[start : index + 1].strip()
                if part:
                    segments.append(part)
                start = index + 1
        tail = value[start:].strip()
        if tail:
            segments.append(tail)
        return [
            SpeakableText(response_id, uuid4().hex, index + 1, part, index == len(segments) - 1)
            for index, part in enumerate(segments)
        ]
