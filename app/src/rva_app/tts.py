from typing import Annotated, assert_never

from pydantic import Field

from rva_schemas.abc.speech import SpeechSynthesizer
from rva_voice_tts.kokoro import KokoroConfig, KokoroSynthesizer
from rva_voice_tts.phonon import PhononConfig, PhononSynthesizer

type SpeechSynthesisConfig = Annotated[PhononConfig | KokoroConfig, Field(discriminator="kind")]
"""Which synthesizer speaks, by its `kind`, and how."""


def synthesizer(config: SpeechSynthesisConfig) -> SpeechSynthesizer:
    """The synthesizer `config` is the `kind` of, its model loaded."""
    match config:
        case PhononConfig():
            return PhononSynthesizer(config)
        case KokoroConfig():
            return KokoroSynthesizer(config)
        case _:
            assert_never(config)
