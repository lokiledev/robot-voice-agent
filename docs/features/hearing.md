# Hearing

Hearing turns sound into sentences. It finds the speech, decides when you have finished, and
writes down what you said, all on this machine and in a few milliseconds. By the end of this
page you will know why Lune answers about 0.8 seconds after you stop talking, and what to change
when it answers too early or too late.

## Try it

```bash
uv run lune listen
```

Talk, then pause. Each turn prints once Lune has decided that you finished, and shows how long the
text took after that.

```text
Could you put the cup on the shelf?  [41 ms after the end of the turn]
```

Add `--camera` to also print which face in view said each turn, and whether it was said to the
robot. Add `--open-rerun` to see the speech probability as a curve.

## How it works

The animation slows the 0.8 seconds down five times and puts each step to scale.

![From the end of your speech to Lune's first word: the pipeline lights up step by step while a bar shows where the time goes](../media/turn.gif)

Five small models run in a row, each doing one job.

1. **The microphone, echo cancelled.** What the speaker plays is subtracted from what the
   microphone hears, so Lune does not hear itself.
2. **Voice activity.** Silero VAD says, for every 32 ms of sound, how likely it is speech.
   Speech starts above 0.5 for 200 ms and stops below 0.35. A 300 ms pre-roll keeps the first
   syllable.
3. **End of turn.** After 200 ms of silence, smart-turn listens to the *sound* of what was said
   and judges whether the sentence is finished. It takes about 35 ms. If it is not finished, Lune
   keeps listening, for up to 1.5 s of silence.
4. **Recognition.** Parakeet writes the whole utterance in about 6 ms on the GPU. A streaming
   model is not needed, because the turn detector already says where the utterance ends.
5. **The echo filter.** A transcript that repeats what Lune said in the last two seconds is
   dropped.

### Why not wait for a fixed silence?

A fixed timeout is either too short, and cuts you off while you think, or too long, and makes
every answer slow. smart-turn reads the end of the sentence instead.

**Example.** You say "I would like... *(a pause of 0.6 s)* ...a coffee."

| | Fixed 500 ms timeout | smart-turn |
|---|---|---|
| After "like" | Turn ends. Lune answers "What would you like?" | Judged unfinished. Lune keeps listening. |
| After "coffee" | Lune already spoke, and now hears a fragment. | Judged finished after 200 ms. Lune answers. |

## Talking over Lune

Speech while Lune talks stops the playback. Because the microphone also hears the room, a
barge-in needs clearer and longer speech than a normal turn: a probability above 0.8 for 400 ms,
against 0.5 for 200 ms.

![A reply is cut off when you talk over it. The history keeps only what was heard](../media/barge-in.gif)

What the history keeps matters: only the part of the reply that was *heard*. The rest is never
said and never remembered, so Lune does not claim to have told you something it did not.

!!! note "Whose speech may interrupt"

    With several people in view, only an engaged person seen speaking can interrupt. A stop word
    interrupts whoever says it. See the design notes on [interaction](../design/ARCHITECTURE.md#interaction).

### Words that never wait for the LLM

Some phrases must work every time, so they are handled in code, before the LLM sees them:

| You say | What happens |
|---|---|
| "stop", "freeze", "halt" | The body stops. |
| "stop talking", "be quiet" | Lune stays quiet until an operator says "you can talk". |

Muting failed as a tool call in a real session, which is why it is code now.

## Tune it

All in `config/default/runtime.yaml`, under `audio.endpoint`:

| Key | Default | Raise it to |
|---|---|---|
| `speech_threshold` | 0.5 | Ignore quieter speech |
| `min_speech_ms` | 200 | Ignore shorter sounds |
| `turn_check_silence_ms` | 200 | Wait longer before judging the end of a turn |
| `max_silence_ms` | 1500 | Let people pause longer in mid-sentence |
| `barge_in_threshold` | 0.8 | Make it harder to interrupt Lune |
| `barge_in_min_speech_ms` | 400 | Make it harder to interrupt Lune |
| `max_turn_ms` | 20000 | Allow longer uninterrupted turns |

## The numbers

On an RTX 4090 and a Ryzen 9 7950X3D:

- From the end of your speech to Lune's first audio: 0.72 to 0.86 s.
- Parakeet: about 6 ms per utterance on TensorRT, against 39 ms and twice the memory on ONNX
  Runtime's CUDA provider.
- smart-turn: about 35 ms.

<div class="in-the-literature" markdown>

## In the literature

- **Timing.** A late answer is felt as disturbing and a very quick one as insincere. Section
  7.4.1 of the HRI textbook reviews why a robot's latency matters, and names incremental
  processing and just-in-time speech synthesis as remedies. Lune does the latter in
  [Speaking](speaking.md).
- **Turn-taking.** Sacks, Schegloff and Jefferson (1974) describe the rules of human turn-taking.
  Skantze (2021) reviews how conversational systems and robots predict the end of a turn from
  more than silence, as smart-turn does.
- **Speech recognition and voice activity.** The textbook covers recognition in section 7.2, voice
  activity detection in 7.2.4 and the limitations of recognition in 7.2.2.
- **Models.** [Silero VAD](https://github.com/snakers4/silero-vad),
  [smart-turn](https://github.com/pipecat-ai/smart-turn) and NVIDIA's Parakeet TDT, a
  token-and-duration transducer.

</div>

## Go deeper

The design notes explain [Voice](../design/ARCHITECTURE.md#voice) in full: TensorRT, the echo
canceller, the simulated room as a microphone, and why the names of people are checked against
what was said.
