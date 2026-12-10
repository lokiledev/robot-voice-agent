# Why a cascade?

Lune hears with a chain of small models: voice activity, end of turn, recognition, then the LLM,
then speech synthesis. Newer voice models do it all in one network and can listen while they speak.
This page compares the two, using one short exchange, and says what Lune keeps, what it gives up
and why.

## Watch the lesson first

OpenAI's lesson [Evolution of voice agents](https://www.youtube.com/watch?v=iuVLXY4x9ic) (4 minutes)
explains three generations of voice systems with the same example: a person asking for lunch ideas
and answering "Mm-hmm". We follow its vocabulary here.

<figure class="scene" markdown>
<iframe src="https://www.youtube-nocookie.com/embed/iuVLXY4x9ic" title="Evolution of voice agents, by OpenAI" style="aspect-ratio: 16 / 9; height: auto;" loading="lazy" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
<figcaption>Evolution of voice agents, OpenAI. Cascaded systems from 00:00, realtime models from 01:21, full duplex from 02:20.</figcaption>
</figure>

## The same question, three ways

![The lunch exchange as a cascade, as a realtime model and as a full duplex model: timelines of what you say and what the assistant says](media/duplex.gif)

| | Cascade | Realtime model | Full duplex |
|---|---|---|---|
| **Models** | Speech to text, LLM, text to speech | One model for audio in and out | One model that listens and speaks at once |
| **Delay** | Each handoff adds some | Lower, a single model | Lowest, it can start before you end |
| **Who decides it is your turn** | A voice activity detector, then a model of whether the sentence is complete | The same kind of detector | The model, many times a second |
| **"Mm-hmm" while it speaks** | Can cut it off or become a turn | The same risk | Told apart from an interruption |
| **Tone and emphasis** | Lost in the transcript | Kept in the audio | Kept in the audio |
| **Deeper work** | The LLM and its tools | The same model reasons and calls tools | Can hand off to another model or agent |

## What Lune does about each limit

**Delay.** Each handoff is short and the rest overlaps. Recognition takes about 6 ms, the end-of-turn
check about 35 ms, and speech starts on the first complete sentence instead of the whole reply.
The first word comes about 0.8 s after you stop talking. See [Hearing](features/hearing.md) and
[Speaking](features/speaking.md).

**Turns.** The lesson says that more advanced systems also consider whether what you said sounds
complete. That is smart-turn, which judges the sound of the sentence after 200 ms of silence, so
that "I would like..." is not an answer.

**Backchannels.** A quiet "Mm-hmm" must not stop the agent. While Lune talks, a barge-in needs a
speech probability above 0.8 for 400 ms, against 0.5 for 200 ms when it is quiet. With several
people in view, only someone engaged who is seen speaking can interrupt. Lune does not understand
what you said before it stops, though: a long "Mm-hmm, yes, I see" can still cut it off. Telling
an acknowledgment from an interruption is the clearest thing a full duplex model does better.

**Tone.** The transcript loses it, and Lune has no remedy for it today. What the camera adds is
other cues: which face is speaking, whether they look at the robot, whether they are close enough
to be talking to it. A voice-only model does not have those.

**Deeper work.** The lesson's second idea is to separate the conversation from the work behind it, so
that the voice keeps going while something else does the job and reports back. Lune does this inside
its agent. Every body action is a tool call that returns at once, runs in the background, and
comes back as news in the first person: "You put the cup on the shelf." The robot keeps talking
while its body works. See [How it fits together](overview.md#follow-one-sentence).

## Why Lune is still a cascade

Two kinds of speech-to-speech model exist, and Lune rules both out for now.

| What Lune needs | Cascade | Open duplex models, like Moshi | Hosted realtime models |
|---|---|---|---|
| A text history it can edit, to keep only what was heard | Yes | No text history to edit | Not in the lesson |
| Its own system prompt, with a character and the robot's skills | Yes | No system prompt of its own | Yes |
| Tool calls checked in code, one body action at a time | Yes | No tool calls | Yes, through the vendor's interface |
| Permission rules applied to the text, before the LLM sees it | Yes, the text is in hand | The input is audio | The input is audio |
| No audio or video leaving the machine | Yes | Yes | No |

The first two columns come from the [design notes](design/ARCHITECTURE.md#models). The last row
rules out the hosted models, whatever else they offer.

The lesson's second change, a voice model that hands off to a text agent, points to a different split: a duplex front for talking, and an agent behind it for thinking. Lune's agent loop already depends only on interfaces for where utterances come from and
where sentences go, so a front of that kind could replace the voice stack without touching the
loop. That is an observation about the design, not a plan.

<div class="in-the-literature" markdown>

## In the literature

- **Backchannels.** Section 7.4 of the HRI textbook describes back-channeling, the "uh-huh" and
  nods that tell a speaker the listener is still engaged, and why its timing is hard for a robot.
- **Timing.** Section 7.4.1 covers response delay, and incremental processing that starts to act
  before the instruction is finished, which a full duplex model does by design.
- **Turn-taking in systems.** Skantze (2021) reviews turn-taking in conversational systems and robots,
  from silence-based endpointing to models that predict the end of a turn.
- **Speech-to-speech.** [Moshi](https://github.com/kyutai-labs/moshi), from Kyutai, is an open
  full duplex model.

</div>
