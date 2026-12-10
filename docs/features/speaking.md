# Speaking

Speaking turns the LLM's text into sound while the LLM is still writing. It cuts the text into
sentences, speaks each as soon as it is complete, and keeps what was said honest in the history.
By the end of this page you will know why the first word comes early, and how to change the voice,
the pronunciation and the speed.

## Try it

```bash
uv run lune say
```

Type a few sentences. Each line is spoken sentence by sentence, as the agent would, and the
terminal prints how long it took.

```text
Type sentences to hear them. Ctrl+D to stop.
Hello, I am Lune. I like to look at things.
[0.4 s] Hello, I am Lune. I like to look at things.
```

Try another voice with `--voice`:

```bash
uv run lune say --voice bf_emma
```

## How it works

A reply is a stream of tokens. Waiting for all of it would delay the first word by the time the
LLM takes to write it, and by the time the synthesizer takes to say it. Lune does neither.

![A reply of three sentences, spoken when complete against sentence by sentence: the first word comes 0.8 s earlier](../media/sentences.gif)

1. **Cut at the end of each sentence.** The splitter watches the stream for `.`, `!`, `?`, `;` or
   `:` followed by a space, or for a new line, and hands over each sentence as it completes.
2. **Synthesize it at once.** Kokoro-82M takes about 100 ms for a sentence on the GPU.
3. **Play while the next is prepared.** A sentence takes longer to say than the rest takes to
   prepare, so after the first, the speaker is never waiting.
4. **Remember what was heard.** If you interrupt, the history keeps only the sentences that were
   played. See [talking over Lune](hearing.md#talking-over-lune).

### What never reaches the speaker

The synthesizer would read out anything it is given, so the text is cleaned on its way:

- **Stage directions.** Everything between two asterisks is removed: `*waves*` is never said. Once
  one is in the history, the LLM writes one in every reply after, so they are dropped before
  they get there. The profile's `speaking_style` asks for no markdown, since everything is read
  aloud.
- **Events.** What the body reports, such as "task succeeded", is told to the LLM, never said. A
  reply that starts to write one is stopped.

## Follow an example

You ask: "Tell me about yourself." The timings are illustrative, in the range measured below.

| Time | What happens |
|---|---|
| 0.00 s | The LLM starts to write: "I'm Lune, a curious and studious assistant." |
| 0.25 s | The first sentence is complete. The splitter hands it to Kokoro. |
| 0.35 s | The speaker starts: "I'm Lune, a curious and studious assistant." |
| 0.55 s | The second sentence is complete and synthesized, waiting for its turn. |
| 1.75 s | The first sentence ends. The second starts with no gap. |

If you wait for the whole reply instead, the first word would come after the LLM finished and
Kokoro synthesized everything: 1.15 s in this example, against 0.35 s.

## Make it your own

| What | Where | Example |
|---|---|---|
| The voice | `tts.voice` | `af_heart`, `bf_emma`, `am_fenrir` (Milo's) |
| The speed | `tts.speed` | `1.0` |
| A word said wrongly | `tts.respellings` | `{written: "Reachy", spoken: "Reechy"}` |
| How the character talks | `character.yaml`, `speaking_style` | "Short spoken sentences, no lists or markdown." |

A respelling replaces a whole word, in any case, just before synthesis. The history keeps the
written word.

## The numbers

On an RTX 4090:

- LLM: about 120 tokens per second. First token in 110 to 175 ms, first sentence in 180 to 330 ms.
- Kokoro: about 100 ms a sentence.
- Through speakers with echo cancellation, Lune finished a five-sentence paragraph without
  interrupting itself. Without it, Lune cut itself off in the first sentence.

<div class="in-the-literature" markdown>

## In the literature

- **Speech production.** Section 7.5 of the HRI textbook follows speech synthesis from parametric
  and concatenative voices to learned ones that are almost indistinguishable from human speech.
  Kokoro is a small learned model, based on StyleTTS 2.
- **Just-in-time synthesis.** Section 7.4.1 notes that a robot speaking before it has a plan to
  finish the sentence, and incremental dialogue processing, are promising ways to cut the delay
  of a sequential pipeline (Baumann and Schlangen, 2012). Sentence streaming is the simple version.
- **Fillers.** The same section mentions conversational fillers to hide the latency. Lune does not
  use them: its first sentence comes early enough.
- **Speech-to-speech models.** Models such as Kyutai's Moshi reason over audio and are very fast.
  They have no text history to edit, no tool calls and no system prompt of their own, which an
  agent that drives a robot needs. That is why Lune uses a cascade. [Why a
  cascade](../why-a-cascade.md) compares the two designs, and the
  [design notes](../design/ARCHITECTURE.md#models) discuss the choice.

</div>
