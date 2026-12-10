<h1 align="center"><img src="docs/media/lune-banner.svg" alt="Lune" width="600"></h1>

**A fully local, multimodal agent for a humanoid robot, that knows who may give it orders.**

Lune hears and sees the people around it, answers out loud in under a second, and acts in the
world through the robot's skills, but only for the people it recognizes and trusts. Every model
runs locally, on one PC with a single GPU.

![The session page during a conversation: the camera with the recognized speaker and what they just said, the robot's actions, and the dialogue with every tool call](docs/media/demo.gif)

*The session page, live: while a VLA task holds the body, the operator asks for the next job and
Lune answers, its gaze on the speaker; the actions the busy body cannot take are dimmed.*

## Why it's interesting

- **Everything runs locally.** The LLM (Qwen3.5-35B-A3B in llama.cpp), speech recognition
  (Parakeet), speech synthesis (Kokoro), turn-taking (Silero VAD, smart-turn) and face
  recognition (YuNet, SFace) all run on one PC with a single GPU. No cloud API, no account, and
  no audio or video leaves the machine.
- **It hears and sees.** Voice and camera feed the same agent. Lune knows who is in front of
  it, greets people by name, learns new ones, and knows who said what.
- **It knows who may give orders.** Anyone can talk with it, but only operators it recognizes
  can set the robot in motion, and they can authorize or revoke others by voice ("Lune, authorize
  Bob"). The rules are enforced in code, so a confused LLM cannot get around them, and "stop" or
  "stop talking" work every time without asking the LLM.
- **Conversation that feels live.** A turn-taking model decides when you have finished, and the
  reply is spoken sentence by sentence: the first word comes about 0.8 s after you stop talking.
  Talk over Lune and it stops to listen.
- **Every robot skill is a tool call that runs in the background.** Picking something up (a VLA
  policy), walking, a gesture: each one starts, reports its status, can be cancelled, and tells
  the agent when it ends. Lune keeps talking while its body works, and knows which actions cannot
  run together.
- **You can watch it think.** A live web page shows the camera with the tracked faces, the
  conversation with every tool call, and which actions hold the body. Each session is also
  recorded, to replay in [rerun](https://rerun.io).

## How it works

```mermaid
flowchart LR
    mic([Microphone]) -- speech --> lune
    cam([Camera]) -- video --> lune
    lune["Lune<br/>listen · see · think · speak"] -- speech --> spk([Speaker])
    lune <-- "chat and tool calls" --> llm([Local LLM])
    lune <-- "tasks, motions,<br/>and how they end" --> body([Robot body])
    lune <-- "live session,<br/>typed messages" --> page([Session page])
```

Speech goes through a cascade, voice activity, end of turn, speech recognition, LLM with tools,
speech synthesis, rather than a speech-to-speech model: driving a robot needs tool calls, an
editable dialogue history and a character prompt of its own. The robot body here is a mock server
with the API a real robot would expose; its tasks and motions take a random time and sometimes
fail. [docs/design/ARCHITECTURE.md](docs/design/ARCHITECTURE.md) zooms in on each part.

## Getting started

### Requirements

Lune runs on Linux only for now.

- **GPU:** an NVIDIA GPU with at least 24 GB of VRAM. Lune was built on an RTX 4090.
- **Memory:** some of the LLM's layers stay in system RAM, so 64 GB of RAM is comfortable.
- **NVIDIA driver** with CUDA 13 support (version 580 or newer). The CUDA libraries the Python
  packages need come with them; the CUDA toolkit is only needed to build llama.cpp.
- **llama.cpp's `llama-server`**, built with CUDA: see
  [llama.cpp's build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).
- **Tools:** [uv](https://docs.astral.sh/uv/) and `ffmpeg`.
- **Devices:** a microphone, speakers or headphones, and a webcam.

### Install

```bash
uv sync
```

Set `llm_server.executable` in `config/default/runtime.yaml` to your `llama-server`, then fetch
the models, about 24 GB:

```bash
hf download unsloth/Qwen3.5-35B-A3B-GGUF Qwen3.5-35B-A3B-Q4_K_M.gguf
hf download istupakov/parakeet-tdt-0.6b-v2-onnx --exclude "*.int8.onnx"
hf download pipecat-ai/smart-turn-v3 smart-turn-v3.2-cpu.onnx
mkdir -p ~/.cache/robot-voice-agent/kokoro && cd ~/.cache/robot-voice-agent/kokoro
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

The voice activity and face models, MediaMTX, which streams the camera to the session page, and
the simulated robot's description download themselves on first use. The TensorRT engines are built on first use too, and kept in
`~/.cache/robot-voice-agent/tensorrt`: about a minute for Parakeet, and about 7 minutes for the
vision models, the first time `lune see` or `lune` starts.

With speakers rather than headphones, Lune needs echo cancellation, or it hears itself and
keeps interrupting its own speech. The default profile listens and speaks through a reSpeaker
XVF3800 array, with a powered speaker on its jack: the array cancels the echo on its chip,
against what it plays. Its stock firmware plays at 16 kHz, which muffles the voice; flash Seeed's
48 kHz one (`respeaker_xvf3800_usb_dfu_firmware_v2.1.1_48k2ch.bin`, from
[their repository](https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY/tree/master/xmos_firmwares/usb))
through the USB-C port next to the jack:

```bash
sudo dfu-util -R -e -a 1 -D respeaker_xvf3800_usb_dfu_firmware_v2.1.1_48k2ch.bin
```

With another microphone, PipeWire's WebRTC echo canceller does it. Set `audio.input_device` to
`rva_ec_source` and `audio.output_device` to `rva_ec_sink` in `runtime.yaml`, then:

```bash
mkdir -p ~/.config/pipewire/pipewire.conf.d && cp config/pipewire/60-rva-echo-cancel.conf ~/.config/pipewire/pipewire.conf.d/
systemctl --user restart pipewire pipewire-pulse wireplumber
```

With headphones, set `audio.input_device` and `audio.output_device` to `null` in `runtime.yaml`
to use the system's default devices instead.

The reSpeaker also tells where it hears speech from, which helps tell who in view is speaking.
Lune asks it over USB, which takes root unless this rule lets you:

```bash
sudo cp config/udev/70-respeaker-xvf3800.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
```

`lune doa` then prints the direction it hears, to check the profile's `transforms` entry, which
says how the array sits relative to the camera. Without the array, set `doa: null`. The
simulation's robot has microphones of its own, which the Reachy profile listens to
(`doa: {kind: robot}`), and the debug window shows where speech comes from on a dial.

### Run

```bash
uv run lune
```

It starts the LLM server, the mock robot and MediaMTX, waits until they are ready, then runs Lune
with its session page: open <http://127.0.0.1:8700> and talk to it. Ctrl+C stops everything. The
default profile is Lune in a computer, with a camera and a microphone and no body: it talks,
knows who is there, and has no tool to move anything. `config/thor` is the humanoid. No
microphone at hand? `uv run lune --text` lets you type, in the terminal or on the page.

The servers' output goes to `~/Captures/robot-voice-agent/servers/`. A server you start yourself
is left alone, so you can keep one running between sessions or watch it in a terminal of its own,
for instance the mock robot with `uv run lune-mock --interactive`, where typing `s`, `f
<reason>` or `t` makes the running action succeed, fail or time out.

### With a simulated Reachy Mini

`config/reachy_mini_sim` is the profile of a Reachy Mini simulated in
[Genesis](https://genesis-world.readthedocs.io): a small desktop robot that talks, gestures with
its head and antennas, and sees people standing in front of it through its head camera.

```bash
uv run lune --profile config/reachy_mini_sim
```

It starts the simulation and the head controller with the other servers; `--open-sim-viewer`
opens Genesis' viewer of the simulation too. The simulated people
are kept apart from the people Lune knows, in a face database made anew for each session, in its
directory: they meet Milo as strangers every run, and the first one Milo learns the name of
becomes its operator. `lune people --profile config/reachy_mini_sim` lists those the latest
session met. The simulation's camera is path traced by Nyx,
which needs an NVIDIA GPU with ray tracing; set `camera_renderer` to `kind: rasterizer` in
`config/reachy_mini_sim/sim.yaml` without one. The people are Rocketbox avatars that
[Blender](https://www.blender.org) bakes once on first use: set `avatars.blender` in `sim.yaml` to
its executable.

The simulated people speak into a PipeWire sink, the simulated room, which the profile listens to
as its microphone:

```bash
cp config/pipewire/61-rva-sim-room.conf ~/.config/pipewire/pipewire.conf.d/
systemctl --user restart pipewire pipewire-pulse wireplumber
```

What happens is a scenario of `rva_robot_sim/scenarios.py`, `sim.yaml`'s `scenario` or
`--scenario` for one run, which picks a scene, the table and the people, and says what they do:
a behavior tree of lines, clips and waits, in which they wait for Milo to have answered before
their next line, for a time, rather than speak at fixed times. A scripted person says their
lines, into the room and out of the reSpeaker for you to
hear; the reSpeaker's echo canceller keeps them out of the microphone, as it does the robot's
voice. A live person speaks with your voice: the reSpeaker's microphone opens their mouth and
`lune-sim` relays it into the room, so the robot hears only what the people in the scene say.

```bash
uv run lune --profile config/reachy_mini_sim --scenario newcomer_as_mia
```

| Scenario | What happens |
|---|---|
| `newcomer` | The default, a minute and a half or more, as long as Milo's answers: its first day as the office's receptionist, on the front desk. Mia and Ben, hungry, talk of the pizzas he ordered, both turned to each other, which Milo does not answer; Mia turns to it and gives her name, becoming its operator; Ben gives his and asks for a long story, which Mia cuts short five seconds in, if it still goes on, as Cleo walks in from out of view with four pizzas and waves; Milo asks the stranger her name, and she asks whether Ben is around |
| `newcomer_as_mia` | The same, with you speaking for Mia: chat with Ben's lines, introduce yourself after she turns to Milo, interrupt its story |
| `greeting` | Mia greets Milo, asks what it can do and for a joke, each once it has answered; Ben listens |
| `greeting_as_ben` | The same, with you speaking for Ben among her lines |
| `greeting_as_mia` | You speak for Mia instead of her lines; Ben listens |
| `still` | Both stand silent in their A-pose |

`newcomer` plays in a reception: the robot stands on its counter and looks down its lounge. The
room is one model, downloaded on first use like the people, ["Luiz IEDA -
Recepção"](https://sketchfab.com/3d-models/d28ffb65c0be48e2b1821e649be0984e) by SrMonteiro,
CC BY 4.0, from Objaverse, and the pizzas Cleo carries are ["Pizza
Box"](https://sketchfab.com/3d-models/pizza-box-f671b486002848adbfe2f3771f3266e3) by ManuMagana,
CC BY 4.0, from there too; a scene of `rva_robot_sim/scenes.py` says where the robot stands in
it and where its lamps hang, since a closed room gets no light from the panorama. The other
scenarios keep the bare floor and the table.

`lune` starts its own simulation, and refuses to start while one is running. The people idle
until everything is up, the agent last, its camera's first frame seen; `lune` then starts the
scenario, and the first line comes 2 or 3 s after. Run by hand, with `lune-sim` and `lune run` or
`lune see`, start it with `uv run npc start`; without an agent, each wait for Milo's answer
times out after a few seconds and the scenario goes on.

### Become an operator

Lune talks with anyone but only acts for operators it recognizes. The first person it learns the
name of, while its face database is empty, becomes an operator: tell it your name the first time
it asks. To be an admin, an operator who can never be revoked:

1. Run `uv run lune see`, face the camera and press `n` to type your name.
2. Run `uv run lune people` to find your user id.
3. Copy `config/admins.example.yaml` to `~/.config/robot-voice-agent/admins.yaml` and add your
   id.

Then authorize others by voice: "Lune, authorize Bob."

## Try each part on its own

| Command | What it does |
|---|---|
| `lune` | Everything: the servers below, then the voice agent with its session page |
| `lune serve-llm` | The LLM server |
| `lune-mock` | The mock robot; `--interactive` to end actions from the terminal |
| `lune-sim` | A Reachy Mini on a table, with people around, simulated in Genesis and rendered by Nyx, serving its joints and head camera; what they do is a scenario of `rva_robot_sim/scenarios.py`, `sim.yaml`'s `scenario` or `--scenario`, their lines synthesized by Kokoro on first use; the people idle until the agent or `npc start` starts it; `--viewer` opens Genesis' viewer. The robot, the people and the room download on first use, and the first start compiles Genesis' kernels, about a minute |
| `lune head --profile config/reachy_mini_sim` | The head controller: moves the simulated head smoothly, within speed limits, to the poses it is sent, and points its camera at the attention's target when `lune see` or the agent runs, drifting back ahead when there is none; it records its telemetry in rerun, in a `head` session: the robot as its joints put it, and the head's measured, sent and goal poses at each state, with the targets; `--open-rerun` streams it to the viewer too; start `lune-sim` first |
| `animate` | An experiment, apart from `lune-sim`: one Rocketbox avatar playing Rocketbox clips one after the other (`--clips static/<name> xyz/<name>...`, `--seconds-each`), blinking, skinned in numpy and rendered by Genesis' rasterizer under studio lights, or by Nyx with `--renderer nyx` and `sim.yaml`'s panorama; writes `animation_body.mp4` and a close-up of the face, `animation_face.mp4` (`--output`). The avatar and the clips download and bake with Blender on first use |
| `npc walk` | Paces one of the simulated people sideways across the robot's view, back and forth (`--person mia`, `--half-width`, `--speed`; `--scenario` if `lune-sim` was given one), to watch the head follow them with `lune head` and `lune see`; Ctrl+C puts them back; start `lune-sim` first |
| `npc start` | Starts the scenario of a running `lune-sim`, whose people idle until then, when no agent does: with `lune see` or `lune sense` |
| `lune robot --profile config/reachy_mini_sim` | Drives the simulated robot's joints, each within its range in the MJCF, or its head through `lune head`, with sliders, and shows its head camera; start `lune-sim` first |
| `lune see --profile config/reachy_mini_sim` | `lune see` through the simulated robot's eyes; start `lune-sim` first |
| `lune serve-video` | MediaMTX, for the camera on the session page |
| `lune listen` | Prints what the microphone hears, turn by turn; with `--camera`, also which face in view said it, and whether to the robot; `--replay clip.mp4` watches and hears a video file instead, `--show-debug-ui` opens the camera window |
| `lune doa` | Prints where the profile's microphone array (`doa`: the reSpeaker, or the simulated robot's) hears speech from, in its own frame and from the camera, to check how the profile places it; `--open-rerun` plots it in rerun, and each of the reSpeaker's beams |
| `lune say` | Speaks each line you type; `--voice` tries another Kokoro voice |
| `lune llm` | Chat with the LLM alone; tool calls are shown, not run |
| `lune prompt` | Prints the system prompt built from the profile |
| `lune see` | Shows the camera with each tracked face, who it is, their gaze, expression and skeleton, beside it the depth, and for each person a timeline of whether they look at the robot, speak and are engaged, with how open their eyes and mouth are; checkboxes choose what is drawn over the camera; with `--open-rerun`, rerun shows the face or hand attended to and each candidate's score; `--no-show-debug-ui` to only log and record, `--no-depth` to leave depth out |
| `lune sense` | `lune see` with the microphone too: which face speaks, from its lips and the sound (Light-ASD, converted to ONNX on first use) |
| `lune rerun` | Opens the latest session's recording in the rerun viewer, with the sound of the microphone and of the robot's voice |
| `lune people` | Lists everyone Lune knows, with admins and operators |
| `lune text` | The whole agent, typing instead of talking |
| `lune run` | The whole voice agent |

`lune run` and `lune text` need the servers running, and take `--ui` for the session page.
These and `lune` take `--open-rerun` to watch the recording live in rerun, `--show-debug-ui`
for the camera's debug window, `--no-video` not to record the camera frames and their depth,
and `--no-camera`. Every command takes
`--profile` to use another robot profile than `config/default`.

A profile's `runtime.yaml` can start with `extends: ../default` and then hold only what differs
from that profile's: `config/thor` and `config/reachy_mini_sim` do. A mapping changes the keys it
names and keeps the rest; a list, a value, a `null`, or a mapping of another `kind`, replaces
what was there.

## Where data lives

Nothing the robot learns or records is written to the source tree. The paths are set in
`config/default/runtime.yaml`:

| What | Where |
|---|---|
| Admins' user ids | `~/.config/robot-voice-agent/admins.yaml` |
| Known faces, names and operators | `~/.local/share/robot-voice-agent/faces.sqlite3`; per session for `config/reachy_mini_sim`, `faces.sqlite3` in the session's directory |
| Session recordings and logs | `~/Captures/robot-voice-agent/` |
| Servers' output, with `lune` | `~/Captures/robot-voice-agent/servers/` |
| MediaMTX | `~/.local/share/robot-voice-agent/mediamtx/` |
| Kokoro model | `~/.cache/robot-voice-agent/kokoro/` |
| Other models | `~/.cache/huggingface/` |

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
uv run ty check
```

Tests that need model weights or a sound device are skipped by default; `uv run pytest -m
download` runs those that need weights. [AGENTS.md](AGENTS.md) describes the package layout and
the conventions the code follows.

## Third-party software

The models, Python packages and programs Lune uses, with their authors and licenses, are listed
in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Speech synthesis pulls in GPL-3.0 components
(phonemizer and espeak-ng, through kokoro-onnx); the notice explains what that means.

## License

Copyright 2026 lokiledev. Licensed under the [Apache License 2.0](LICENSE).
