import asyncio
import time
from collections.abc import AsyncGenerator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from rva_schemas.audio import AudioClip
from rva_schemas.dialogue import Sentence
from rva_schemas.record import Record
from rva_voice_asr.parakeet import ParakeetConfig, ParakeetRecognizer
from rva_voice_audio.config import EndpointConfig
from rva_voice_audio.echo import RobotSpeech
from rva_voice_audio.endpoint import Endpointer
from rva_voice_audio.turn import SmartTurn
from rva_voice_audio.vad import SileroVad
from rva_voice_audio.voice import VoiceInput
from rva_voice_tts.deliveries import Deliveries
from rva_voice_tts.phonon import PhononConfig, PhononProsody, PhononSynthesizer

NEUTRAL = PhononProsody(duration_delta=0.0, gain_db=0.0)
ENDPOINT = EndpointConfig(
    speech_threshold=0.5,
    silence_threshold=0.35,
    min_speech_ms=200,
    barge_in_threshold=0.8,
    barge_in_min_speech_ms=400,
    pre_roll_ms=300,
    turn_check_silence_ms=200,
    max_silence_ms=1500,
    max_turn_ms=20000,
    turn_complete_threshold=0.5,
)


class _NoRecorder:
    def record(self, entry: Record) -> None:
        pass


async def _frames(audio: npt.NDArray[np.float32]) -> AsyncGenerator[npt.NDArray[np.float32]]:
    for start in range(0, len(audio) - 511, 512):
        yield audio[start : start + 512]
        await asyncio.sleep(0)


@pytest.mark.download
@pytest.mark.cuda
# The first run builds Parakeet's TensorRT engines, in about a minute.
@pytest.mark.timeout(180)
async def test_synthesized_request_is_heard_back() -> None:
    tts = PhononSynthesizer(
        PhononConfig(
            model="hf://gradium/phonon-31m-en@92741c5b07d085ff840e26fea8ce43110b87852f",
            language="en",
            quant="q8_0",
            threads=4,
            voice="Trevor",
            deliveries=Deliveries(
                neutral=NEUTRAL, cheerful=NEUTRAL, excited=NEUTRAL, calm=NEUTRAL, sad=NEUTRAL
            ),
            respellings=(),
        )
    )
    request = Sentence(text="Please put the red cup on the shelf.", delivery="neutral")
    clips = [clip async for clip in tts.synthesize(request)]
    clip = AudioClip(
        samples=np.concatenate([clip.samples for clip in clips]), sample_rate=tts.sample_rate
    )
    at_16k = np.interp(
        np.arange(int(clip.duration * 16000)) / 16000,
        np.arange(len(clip.samples)) / clip.sample_rate,
        clip.samples,
    ).astype(np.float32)
    silence = np.zeros(16000, dtype=np.float32)
    starts: list[None] = []
    voice = VoiceInput(
        frames=_frames(np.concatenate([silence, at_16k, silence, silence])),
        vad=SileroVad(),
        endpointer=Endpointer(ENDPOINT, SmartTurn().probability),
        recognizer=ParakeetRecognizer(
            ParakeetConfig(
                engine_cache=Path("~/.cache/robot-voice-agent/tensorrt/parakeet"),
                max_utterance_s=20.0,
            )
        ),
        recorder=_NoRecorder(),
        robot_speech=RobotSpeech(echo_window_s=2, clock=time.monotonic),
        on_speech_start=lambda: starts.append(None),
        may_interrupt=lambda: True,
        split=lambda speech: (speech,),
    )

    utterances = [utterance.text async for utterance in voice.utterances()]

    assert utterances == ["Please put the red cup on the shelf."]
    assert len(starts) == 1
