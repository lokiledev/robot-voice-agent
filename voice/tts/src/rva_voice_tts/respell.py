import re

from rva_pydantic import RVABaseModel


class Respelling(RVABaseModel):
    """A word the synthesizer mispronounces, and a spelling it says right."""

    written: str
    """As the robot writes it, e.g. `Reachy`, which Kokoro says like "Reeky"."""
    spoken: str
    """As the synthesizer should read it, e.g. `Reechy`."""


def respell(text: str, respellings: tuple[Respelling, ...]) -> str:
    """`text` with each respelled word replaced where it stands as a whole word, in any case."""
    for respelling in respellings:
        word = re.compile(rf"\b{re.escape(respelling.written)}\b", re.IGNORECASE)
        text = word.sub(respelling.spoken, text)
    return text
