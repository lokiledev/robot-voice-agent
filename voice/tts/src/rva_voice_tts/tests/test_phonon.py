import pytest

from rva_schemas.audio import AudioClip
from rva_schemas.dialogue import Delivery, Sentence
from rva_voice_tts.deliveries import Deliveries
from rva_voice_tts.phonon import PhononConfig, PhononProsody, PhononSynthesizer

NEUTRAL = PhononProsody(duration_delta=0.0, gain_db=0.0)


@pytest.mark.download
async def test_excited_sentences_are_quicker_and_louder_than_sad_ones() -> None:
    synthesizer = PhononSynthesizer(
        PhononConfig(
            model="hf://gradium/phonon-31m-en@92741c5b07d085ff840e26fea8ce43110b87852f",
            language="en",
            quant="q8_0",
            threads=4,
            voice="Hadley",
            deliveries=Deliveries(
                neutral=NEUTRAL,
                cheerful=NEUTRAL,
                excited=PhononProsody(duration_delta=-0.3, gain_db=2.0),
                calm=NEUTRAL,
                sad=PhononProsody(duration_delta=0.4, gain_db=-4.0),
            ),
            respellings=(),
        )
    )

    async def said(delivery: Delivery) -> list[AudioClip]:
        line = Sentence(text="We won the game, all three rounds of it.", delivery=delivery)
        return [clip async for clip in synthesizer.synthesize(line)]

    excited, neutral, sad = await said("excited"), await said("neutral"), await said("sad")

    assert {clip.sample_rate for clip in excited + neutral + sad} == {24000}
    # Streamed: the first clip is 80 ms of speech, long before the sentence's end.
    assert excited[0].duration == pytest.approx(0.08)
    quick, usual, slow = (sum(clip.duration for clip in clips) for clips in (excited, neutral, sad))
    assert quick < usual < slow
    loud, soft = (max(float(abs(clip.samples).max()) for clip in clips) for clips in (excited, sad))
    assert loud > soft
