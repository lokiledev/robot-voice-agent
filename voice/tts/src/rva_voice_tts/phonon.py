import asyncio
import threading
from collections.abc import AsyncGenerator
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import ptts
from pydantic import Field

from rva_pydantic import RVABaseModel
from rva_schemas.audio import AudioClip
from rva_schemas.dialogue import Sentence
from rva_voice_tts.deliveries import Deliveries, louder
from rva_voice_tts.respell import Respelling, respell


class PhononProsody(RVABaseModel):
    """How a delivery changes Phonon's voice: its pace and its loudness.

    Phonon has no emotion to ask for: a voice's character comes from its embedding, the same for
    every sentence.
    """

    duration_delta: float
    """Phonon's pace: 0 is the voice's own, above is slower, below faster. How much depends on
    the voice: Hadley's sentences are 15% shorter at -0.3, and at most 13% longer, from 0.4."""
    gain_db: float
    """Louder above 0, softer below."""


class PhononConfig(RVABaseModel):
    kind: Literal["phonon"] = "phonon"
    model: str
    """A Hugging Face repo as `hf://owner/name@revision`, downloaded on first use into the Hugging
    Face cache, or a local checkpoint folder. The Phonon 40m models are gated: they need
    `HF_TOKEN` once their terms are accepted."""
    language: Literal["en", "fr", "de", "es", "pt"]
    """Of the text, which Phonon spells out numbers, amounts and symbols in; one of the model's."""
    quant: Literal["f32", "q8_0"]
    """How the weights are held: `q8_0` is quantized at load, smaller and as fast."""
    threads: int = Field(gt=0)
    """CPU threads for the whole process' Phonon models. More than the performance cores is
    slower, and the LLM server runs MoE experts on the CPU too."""
    voice: str
    """A voice of the model or of Gradium's catalog, e.g. `Hadley`; the catalog's voices are
    downloaded on first use."""
    deliveries: Deliveries[PhononProsody]
    respellings: tuple[Respelling, ...]
    """Words replaced before synthesis only: what the robot writes, logs and remembers keeps
    their spelling."""


class PhononSynthesizer:
    """`SpeechSynthesizer` with Phonon on the CPU, streamed from the first 80 ms of a sentence."""

    def __init__(self, config: PhononConfig) -> None:
        self._config: Final = config
        # Sizes a pool shared by all models, before the first one is loaded.
        ptts.set_num_threads(config.threads)
        self._tts: Final = ptts.TTS(
            config.model, quant=config.quant, voice=config.voice, lang=config.language
        )
        self._starting: Final = threading.Lock()

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    async def synthesize(self, sentence: Sentence) -> AsyncGenerator[AudioClip]:
        prosody = self._config.deliveries.of(sentence.delivery)
        text = respell(sentence.text, self._config.respellings)
        stream = await asyncio.to_thread(self._start, text, prosody.duration_delta)
        try:
            while (pcm := await asyncio.to_thread(_next_chunk, stream)) is not None:
                yield AudioClip(
                    samples=louder(pcm, prosody.gain_db), sample_rate=stream.sample_rate
                )
        finally:
            # Cut short, it waits for the chunk being generated: up to half a second.
            await asyncio.to_thread(stream.close)

    def _start(self, text: str, duration_delta: float) -> ptts.AudioStream:
        # The conditions are the model's, read as a stream starts: one under way keeps its own.
        with self._starting:
            self._tts.set_conditions({"duration_delta": duration_delta})
            return self._tts.stream(text)


def _next_chunk(stream: ptts.AudioStream) -> npt.NDArray[np.float32] | None:
    """The stream's next chunk, waiting for it; `None` once it has ended."""
    return next(stream, None)
