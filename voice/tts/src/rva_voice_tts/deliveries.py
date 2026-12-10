from typing import assert_never

import numpy as np
import numpy.typing as npt

from rva_pydantic import RVABaseModel
from rva_schemas.dialogue import Delivery


class Deliveries[Prosody: RVABaseModel](RVABaseModel):
    """How each delivery the LLM can pick sounds, in the terms of one synthesizer."""

    neutral: Prosody
    cheerful: Prosody
    excited: Prosody
    calm: Prosody
    sad: Prosody

    def of(self, delivery: Delivery) -> Prosody:
        match delivery:
            case "neutral":
                return self.neutral
            case "cheerful":
                return self.cheerful
            case "excited":
                return self.excited
            case "calm":
                return self.calm
            case "sad":
                return self.sad
            case _:
                assert_never(delivery)


def louder(samples: npt.NDArray[np.float32], gain_db: float) -> npt.NDArray[np.float32]:
    """`samples` made louder by `gain_db`, or softer below 0, clipped to [-1, 1]."""
    return np.clip(samples * 10 ** (gain_db / 20), -1.0, 1.0)
