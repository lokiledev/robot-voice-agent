import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Final, Literal

import numpy as np
from kokoro_onnx import Kokoro
from onnxruntime import InferenceSession, SessionOptions, preload_dlls  # ty: ignore[possibly-missing-import]  # onnxruntime imports these inside a try block
from pydantic import Field

from rva_pydantic import RVABaseModel
from rva_schemas.audio import AudioClip
from rva_schemas.dialogue import Sentence
from rva_voice_tts.deliveries import Deliveries, louder
from rva_voice_tts.respell import Respelling, respell

_SAMPLE_RATE: Final = 24000


class KokoroProsody(RVABaseModel):
    """How a delivery changes Kokoro's voice: its pace and its loudness."""

    speed: float = Field(gt=0)
    """1 is the voice's own pace; 1.2 is a fifth faster."""
    gain_db: float
    """Louder above 0, softer below."""


class KokoroConfig(RVABaseModel):
    kind: Literal["kokoro"] = "kokoro"
    model_path: Path
    """kokoro-v1.0.onnx from the kokoro-onnx releases; `~` is expanded."""
    voices_path: Path
    """voices-v1.0.bin from the kokoro-onnx releases; `~` is expanded."""
    voice: str
    """Voice name, e.g. am_michael or af_heart."""
    deliveries: Deliveries[KokoroProsody]
    respellings: tuple[Respelling, ...]
    """Words replaced before synthesis only: what the robot writes, logs and remembers keeps
    their spelling."""


class KokoroSynthesizer:
    """`SpeechSynthesizer` with Kokoro-82M on the GPU, one clip per sentence at 24 kHz."""

    def __init__(self, config: KokoroConfig) -> None:
        self._config: Final = config
        # Load the CUDA 13 libraries from the wheels before any system cuDNN built for CUDA 12.
        preload_dlls()
        options = SessionOptions()
        options.log_severity_level = 3
        session = InferenceSession(
            config.model_path.expanduser(),
            sess_options=options,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._kokoro: Final = Kokoro.from_session(session, str(config.voices_path.expanduser()))

    @property
    def sample_rate(self) -> int:
        return _SAMPLE_RATE

    async def synthesize(self, sentence: Sentence) -> AsyncGenerator[AudioClip]:
        prosody = self._config.deliveries.of(sentence.delivery)
        samples, sample_rate = await asyncio.to_thread(
            self._kokoro.create,
            respell(sentence.text, self._config.respellings),
            voice=self._config.voice,
            speed=prosody.speed,
        )
        assert sample_rate == _SAMPLE_RATE, f"Kokoro makes {_SAMPLE_RATE} Hz, not {sample_rate}"
        yield AudioClip(
            samples=louder(samples.astype(np.float32), prosody.gain_db), sample_rate=sample_rate
        )
