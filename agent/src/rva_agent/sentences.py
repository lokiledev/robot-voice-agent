import re
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Final, get_args

from loguru import logger
from pydantic import TypeAdapter, ValidationError

from rva_schemas.dialogue import Delivery, Sentence

_SENTENCE_END: Final = re.compile(r"(?<=[.!?;:])\s+|\n+")
_TAG: Final = re.compile(r"\s*\[([^\[\]]*)\]\s*")
_BEFORE_PUNCTUATION: Final = re.compile(r"\s+(?=[.,!?;:])")
DELIVERIES: Final = get_args(Delivery.__value__)
_DELIVERY: Final = TypeAdapter(Delivery)


async def split_sentences(chunks: AsyncIterator[str]) -> AsyncGenerator[str]:
    """Regroup streamed text into sentences, yielding each as soon as it is complete."""
    buffer = ""
    async for chunk in chunks:
        buffer += chunk
        while end := _SENTENCE_END.search(buffer):
            sentence, buffer = buffer[: end.start()].strip(), buffer[end.end() :]
            if sentence:
                yield sentence
    if buffer.strip():
        yield buffer.strip()


async def read_deliveries(sentences: AsyncIterator[str]) -> AsyncGenerator[Sentence]:
    """Each sentence of a reply, with how it should sound, its tags taken out.

    A tag such as "[excited]" sets the delivery of the sentence it is in and of those after, up
    to the next; a reply starts neutral. Any other tag, like "[laughs]", is dropped: it would be
    read out.
    """
    delivery: Delivery = "neutral"
    async for text in sentences:
        for tag in _TAG.findall(text):
            if (known := _delivery(tag)) is not None:
                delivery = known
            else:
                logger.info("Not said, from the reply: tag [{}]", tag)
        if said := untagged(text):
            yield Sentence(text=said, delivery=delivery)


def untagged(text: str) -> str:
    """`text` without its tags, as it is said."""
    return _BEFORE_PUNCTUATION.sub("", _TAG.sub(" ", text)).strip()


def _delivery(tag: str) -> Delivery | None:
    try:
        return _DELIVERY.validate_python(tag.strip().lower())
    except ValidationError:
        return None


class StageDirections:
    """Takes stage directions, like "*waves*", out of a reply as it streams in.

    The speech synthesizer would read them out, asterisks and all, and once one is in the history
    the LLM writes one in every reply after. Everything between two asterisks goes, emphasis
    too: "I *love* it" is said "I  it".
    """

    def __init__(self) -> None:
        self._inside = False
        self.removed: list[str] = []
        """The stage directions taken out so far, without their asterisks."""

    def strip(self, chunk: str) -> str:
        """The next `chunk` of the reply, without what is between asterisks."""
        kept: list[str] = []
        for index, part in enumerate(chunk.split("*")):
            if index > 0:
                self._inside = not self._inside
                if self._inside:
                    self.removed.append("")
            if self._inside:
                self.removed[-1] += part
            else:
                kept.append(part)
        return "".join(kept)
