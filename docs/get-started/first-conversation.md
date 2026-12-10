# Your first conversation

You will bring Lune up one part at a time, so that you can check each by ear or by eye, then
run the whole agent. Every command works on its own, with no other server running.

```mermaid
flowchart LR
    say["1. say<br/>a voice"] --> listen["2. listen<br/>ears"] --> see["3. see<br/>eyes"] --> llm["4. llm<br/>a mind"] --> all["5. lune<br/>everything"]
```

## 1. Give it a voice

```bash
uv run lune say
```

Type a sentence and press Enter. Kokoro speaks it and prints how long it took to start.

```text
Type sentences to hear them. Ctrl+D to stop.
Hello, I am Lune. I like to look at things.
[0.4 s] Hello, I am Lune. I like to look at things.
```

Try another voice with `uv run lune say --voice bf_emma`. [Speaking](../features/speaking.md)
explains how a reply becomes sentences.

## 2. Give it ears

```bash
uv run lune listen
```

Talk, then pause. Each turn prints once the end-of-turn model decides you have finished, with how
long after that the text was ready.

```text
Could you put the cup on the shelf?  [41 ms after the end of the turn]
```

Say "I would like... a coffee" with a long pause after "like". The turn does not end at the pause,
because smart-turn hears that the sentence is unfinished. [Hearing](../features/hearing.md) shows
how.

## 3. Give it eyes

```bash
uv run lune see
```

A window opens with your camera, a box around each face, and a label. Press `n` to type a name for
the nearest face in the terminal, and `q` to quit. Stand up, sit down, and look away: the faces
come and go in the log, and the timeline under the camera shows who looks at the robot.
[Seeing](../features/seeing.md) explains what each part of the window means.

No webcam on this machine? `uv run lune listen --replay clip.mp4` watches and hears a video file
instead, at its own pace.

## 4. Give it a mind

```bash
uv run lune serve-llm
```

In another terminal:

```bash
uv run lune llm
```

You chat with the language model alone. Tool calls are shown but not run, so you can see what the
model would do before it can do anything. `uv run lune prompt` prints the system prompt built from
the profile.

## 5. Put it all together

```bash
uv run lune
```

It starts the LLM server, the mock robot and MediaMTX, waits until each is ready, then runs the
agent. Open <http://127.0.0.1:8700> for the session page and talk.

No microphone at hand? `uv run lune --text` lets you type, in the terminal or on the page.

!!! info "The first person it meets becomes its operator"

    Lune talks with anyone but only acts for operators it recognizes. On a fresh robot, the first
    person it learns the name of becomes one. Tell it your name the first time it asks. See
    [Lune as an assistant](../usage/lune-agent.md#become-an-operator) to become an admin, and to
    authorize others by voice.

## Where to go next

- [How it fits together](../overview.md) shows how the five steps above connect.
- [Features](../features/index.md) goes through each part with an example.
