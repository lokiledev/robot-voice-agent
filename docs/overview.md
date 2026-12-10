---
hide:
  - toc
---

# How it fits together

This page gives you the whole of Lune on one screen, then follows a single sentence through it.
Every block of the map leads to the page that explains it.

<figure class="scene" markdown>
<iframe id="lune-map" src="../scenes/architecture-map.html" title="Map of Lune's parts" style="aspect-ratio: 1040 / 640; height: auto;" loading="lazy" allowfullscreen></iframe>
<div class="scene-actions">
<button type="button" class="md-button" onclick="document.getElementById('lune-map').requestFullscreen()">Full screen</button>
<a class="md-button" href="../scenes/architecture-map.html" target="_blank" rel="noopener">Open in a new tab</a>
</div>
<figcaption>The map. Hover a block to read what it does, click it to go deeper. Dashed lines carry data: audio in blue-green, video in blue, decisions in gold, thoughts in violet, speech in green and the body's commands in pink.</figcaption>
</figure>

## Read the map from left to right

**Senses.** A microphone array and a camera. The camera can be a webcam, a video file or the head
camera of a simulated robot. The array cancels Lune's own voice from what it hears.

**Perception.** [Hearing](features/hearing.md) turns sound into sentences. [Seeing](features/seeing.md)
turns pixels into people: who they are, where they look, what their bodies do. Two parts look at
both senses at once. The active speaker tells which face is talking, from lips and sound
together. The attention picks the face or hand worth looking at.

**Interaction.** Where perception meets the dialogue. It decides who is paying attention to the
robot, which face said each sentence, and whether it was said to the robot. What is not said to
the robot never reaches the LLM.

**Mind.** The dialogue loop takes one thing at a time: a sentence, a person arriving, an action
ending. It asks the language model, runs the tools it calls, and lets the permission rules decide
who may start what. The rules live in code, not in the prompt.

**Voice and body.** [Speaking](features/speaking.md) says the reply, one sentence at a time. The
head follows the attention. The robot body runs tasks, walks and gestures, each as a tool call
that reports how it ends.

## Follow one sentence

You say "Could you put the cup on the shelf?" The diagram below is the trip of that sentence, and
of the answer.

```mermaid
sequenceDiagram
    autonumber
    actor U as Person
    participant V as Hearing
    participant A as Dialogue loop
    participant L as LLM
    participant S as Speaking
    participant R as Robot body

    U->>V: "Could you put the cup on the shelf?"
    V->>A: sentence, with who said it
    A->>L: turn, tagged [Alice, track 3]
    L-->>A: "Sure." and start_task(...)
    A->>S: "Sure."
    A->>R: start the task (operators only)
    Note over U,R: The body is busy, the conversation is not
    U->>V: "What's your name?"
    A->>L: turn, tagged "your body is busy"
    L-->>A: "I'm Lune."
    R-->>A: succeeded
    A->>L: "You put the cup on the shelf."
    L-->>A: "The cup is on the shelf."
    A->>S: "The cup is on the shelf."
```

Three things to notice:

1. **The sentence arrives tagged.** The LLM is told who speaks and what the body is doing,
   because it follows the text of a turn far better than the rules of its system prompt.
2. **The action returns at once.** `start_task` does not wait for the cup. The body works while the
   conversation goes on.
3. **The end comes back as news.** When the task ends, the loop tells the LLM in the first person
   ("You put the cup on the shelf"), and the reply sounds like Lune's own.

## What runs where

Everything runs on one PC. Each box is a process you can start alone.

| Process | Command | What it is |
|---|---|---|
| Agent | `lune run`, `lune text` | One asyncio loop with voice, vision, dialogue and the session page |
| LLM server | `lune serve-llm` | llama.cpp with an OpenAI-compatible API |
| Robot API | `lune-mock` | The mock of what a real robot would serve: tasks, motions, gaze |
| Simulated robot | `lune-sim` | A Reachy Mini in Genesis, with people |
| Head controller | `lune head` | Moves the simulated head smoothly to where the attention looks |
| MediaMTX | `lune serve-video` | Streams the annotated camera to the session page |

`lune` starts all it needs, one after the other, each once the one before is ready, and stops them
on exit.

## The code follows the same shape

The repository is one uv workspace. Each domain has a schemas package for its data types and
interfaces, and implementations depend on the schemas, never on each other. Only `rva-app` imports
implementations. The [design notes](design/ARCHITECTURE.md#4-code) list every package.

## Where to go next

<div class="grid cards" markdown>

-   [**Hearing**](features/hearing.md)

    How speech becomes a sentence, and how Lune knows you have finished.

-   [**Speaking**](features/speaking.md)

    How a reply starts sounding before it is written.

-   [**Seeing**](features/seeing.md)

    How faces are found, followed and recognized.

-   [**Why a cascade**](why-a-cascade.md)

    Why Lune chains models instead of using one speech-to-speech model.

-   [**Two ways to use it**](usage/index.md)

    Lune on a desk, or Milo in a simulated room.

</div>
