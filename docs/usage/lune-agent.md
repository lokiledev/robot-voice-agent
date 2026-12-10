# Lune as an assistant

You will run the whole agent with its session page, meet its permission rules by trying them, and
see how a task runs in the background while the conversation goes on.

## Run it

```bash
uv run lune
```

It starts the LLM server, the mock robot and MediaMTX, waits until each is ready, then runs Lune.
Open <http://127.0.0.1:8700> and talk. Ctrl+C stops everything.

The default profile is Lune in a computer, with a camera and a microphone and no body. It talks and
knows who is there. `config/thor` is the humanoid. No microphone at hand? `uv run lune --text`
lets you type, in the terminal or on the page.

## The session page

![The session page during a conversation: the camera with the recognized speaker and what they just said, the robot's actions, and the dialogue with every tool call](../media/demo.gif)

| Where | What it shows |
|---|---|
| **Camera** | The tracked faces with their names, and the last sentence under the speaker's face |
| **Conversation** | The dialogue sentence by sentence as Lune speaks, with each tool call and how actions end |
| **Actions** | Every tool grouped by the part of the body it uses. What holds the body glows. What it excludes is dimmed. |

The page is one more recorder: it gets the same entries as the rerun recording, and a page opened
mid-session first receives the whole session so far. Typed lines join the microphone's.

## Who may give orders

Lune talks with anyone. It only acts for **operators** it recognizes.

| Role | How you become one | Can |
|---|---|---|
| Anyone | Be in front of the camera | Talk, ask who is here, ask for gestures |
| Operator | Be the first person Lune learns the name of on a fresh robot, or be authorized by voice | Start tasks and walks, authorize and revoke others |
| Admin | Be listed in `~/.config/robot-voice-agent/admins.yaml` | Everything, and can never be revoked |

### Become an operator

1. Run `uv run lune see`, face the camera and press `n` to type your name.
2. Run `uv run lune people` to find your user id.
3. Copy `config/admins.example.yaml` to `~/.config/robot-voice-agent/admins.yaml` and add your id.

Then authorize others by voice: "Lune, authorize Bob."

### The rules are in code

The tools check permissions themselves, so a slip of the LLM cannot bypass them. They are only
obeyed while the camera recognizes the person as the face in front. What an operator started runs to
its end. Without a camera, nobody can be recognized, so anyone may make the robot act.

Two things always work, handled without asking the LLM:

- "Stop" stops the body, whoever says it.
- "Stop talking" mutes Lune until an operator says "you can talk".

## A task runs in the background

The session page above shows it. While a VLA task holds the body, the operator asks for the next
job and Lune answers.

1. "Lune, can you clean up the lab, please?" The LLM calls `start_task`. It returns at once.
2. The Actions board shows **VLA task** glowing, and the actions it excludes dimmed.
3. "What's your name?" Lune answers. The body is busy, the conversation is not.
4. "Okay, when you're done, can you move the boxes away?" Lune says it will, and waits for the first
   task to end rather than starting a second: actions that hold the body exclude each other, and a
   second is refused, not queued.
5. The task ends. The loop tells the LLM in the first person ("You wiped the workbench"), and the
   reply sounds like Lune's own.

### The mock robot

The body here is a mock with the API a real robot would serve. Its tasks take 5 s to 2 min, walks
5 to 30 s, animations 2 to 8 s, and some fail or time out at random. To end actions yourself:

```bash
uv run lune-mock --interactive
```

Type `s` to make the running action succeed, `f <reason>` to fail it, or `t` to time out.
Lune keeps the servers it started in `~/Captures/robot-voice-agent/servers/`. A server you start
yourself is left alone, so you can keep the mock running between sessions.

## Make it yours

Copy `config/default` to a directory of your own and edit it.

```yaml title="character.yaml"
name: Lune
personality: >-
  Curious and studious: treats every question, and every person, as something worth understanding
  properly. Precise and direct, with a dry wit.
speaking_style: >-
  Short spoken sentences, no lists or markdown, since everything is read aloud.
verbosity: terse
```

```yaml title="capabilities.yaml"
body: a virtual assistant who lives in a computer, with a camera and a microphone
walks: false
skills: []
constraints:
  - Has no body, so cannot go anywhere, nor fetch, carry or touch anything.
```

Run it with `uv run lune --profile config/yours`. `capabilities.yaml` matters most: the LLM should
phrase VLA tasks the way the policy was trained.

## Where data lives

Nothing the robot learns or records is written to the source tree.

| What | Where |
|---|---|
| Admins' user ids | `~/.config/robot-voice-agent/admins.yaml` |
| Known faces, names and operators | `~/.local/share/robot-voice-agent/faces.sqlite3` |
| Session recordings and logs | `~/Captures/robot-voice-agent/` |
| Models | `~/.cache/robot-voice-agent/` and `~/.cache/huggingface/` |

Replay the latest recording, with the sound, in the [rerun](https://rerun.io) viewer:

```bash
uv run lune rerun
```
