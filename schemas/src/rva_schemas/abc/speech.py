from collections.abc import AsyncIterator
from typing import Protocol

from rva_schemas.audio import AudioClip
from rva_schemas.dialogue import Sentence


class SpeechRecognizer(Protocol):
    async def transcribe(self, clip: AudioClip) -> str:
        """Transcribe one complete utterance."""
        ...


class SpeechSynthesizer(Protocol):
    @property
    def sample_rate(self) -> int:
        """Of every clip it yields, in Hz."""
        ...

    def synthesize(self, sentence: Sentence) -> AsyncIterator[AudioClip]:
        """Synthesize one sentence as its delivery says, yielding audio as soon as it is ready."""
        ...
