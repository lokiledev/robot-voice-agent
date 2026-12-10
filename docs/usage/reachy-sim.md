# The Reachy Mini simulation

You will run Milo, a simulated Reachy Mini on a desk, with people around it who talk and move. Milo
sees them through its head camera, hears them through simulated microphones, and turns its head
towards whoever draws its attention. No robot and no webcam needed.

![Milo's head camera in the simulation, seen by Lune's vision: two faces tracked, with a skeleton, an eye gaze and an engagement score each](../media/sim-reception.png)

The picture above is `lune see` on the `greeting` scenario, filmed on a laptop. The face boxes,
skeletons, gaze arrows and engagement scores are Lune's, drawn over what the robot's camera sees.
Here the camera was rendered flat with the rasterizer, since this laptop's GPU cannot ray trace.
With Nyx, the people and the room are lit like a photograph.

## What is simulated

| Part | How |
|---|---|
| **The robot** | A Reachy Mini in [Genesis](https://genesis-world.readthedocs.io). Its servos are modeled as Dynamixels, so the head has weight and a dead band, as on the robot. |
| **The camera** | Rendered by Nyx, a path tracer, in about 4 ms at 1280 by 720, through the head's link. |
| **The people** | Microsoft Rocketbox avatars with photographed faces, which the face detector takes. They speak with Kokoro voices, gesture and walk. |
| **The room** | A furnished reception, or a bare table, lit by an HDRI from Poly Haven. |
| **The ears** | Microphones in the head, which hear the loudest person speaking from their head. |

## Run it

```bash
uv run lune --profile config/reachy_mini_sim
```

It starts the simulation, the head controller and the other servers, then the agent. `--open-sim-viewer`
opens Genesis' viewer too, to watch the robot and the people from outside. Open
<http://127.0.0.1:8700> for the session page.

!!! info "Before the first run"

    - The camera needs an NVIDIA GPU with ray tracing, which Nyx pairs with PyTorch's CUDA device.
      If Nyx fails to start, or you have no such GPU, set `camera_renderer` to
      `kind: rasterizer` in `config/reachy_mini_sim/sim.yaml`. The picture is flat but the
      vision works the same.
    - The people are baked by [Blender](https://www.blender.org) on first use. Set
      `avatars.blender` in `sim.yaml` to its executable.
    - The simulated people speak into a PipeWire sink, which Milo listens to as its microphone:

      ```bash
      cp config/pipewire/61-rva-sim-room.conf ~/.config/pipewire/pipewire.conf.d/
      systemctl --user restart pipewire pipewire-pulse wireplumber
      ```

    The robot, the people and the room download on first use. The first start compiles Genesis'
    kernels, about a minute.

The people Milo meets are kept apart from the people Lune knows, in a face database made anew for
each session. They are strangers every run, and the first one Milo learns the name of becomes its
operator. `uv run lune people --profile config/reachy_mini_sim` lists those the latest session met.

## Pick what happens

A **scenario** picks a scene, the table and the people, and says what they do. Each is a behavior
tree of lines, clips and waits. People wait for Milo to have answered before their next line,
rather than speak at fixed times.

```bash
uv run lune --profile config/reachy_mini_sim --scenario newcomer_as_mia
```

| Scenario | What happens |
|---|---|
| `newcomer` | In a reception. Mia and Ben chat, then meet Milo one after the other. Cleo walks in with four pizzas and waves. Milo asks the stranger her name. |
| `newcomer_as_mia` | The same, with you speaking for Mia into the microphone. |
| `greeting` | Mia greets Milo, asks what it can do and for a joke, each once it has answered. Ben listens. |
| `greeting_as_ben`, `greeting_as_mia` | You speak for one of them. |
| `still` | Both stand silent in their A-pose. |

### Example: `greeting`

| What happens | What it shows |
|---|---|
| Mia and Ben stand in view | The camera tracks two faces. Neither is known, so each is `unknown` with a track number. |
| Each looks towards the robot or away | Their engagement scores rise and fall. Above the threshold the person is `engaged`. |
| Mia turns to Milo and greets it | The active speaker finds her lips moving. Interaction says it was said to the robot. |
| Milo's head turns to her | Speaking raised her attention score above Ben's. |
| Milo answers, Mia asks what it can do | The scenario waited for Milo's reply to end. |
| Ben stays silent and still | Habituation lowers his score over time, so the head stays with Mia. |

## The head follows the attention

Milo has no tool to turn towards someone. Its head follows the visual attention on its own: the
point the attention picked, in the camera's frame, goes to the head controller, which turns the head
smoothly towards it.

1. The vision loop scores each face and hand in view and picks one.
2. The target goes to the head controller with the time of the frame it was seen in.
3. The controller places the point in the robot's base frame from where the head was *then*, so
   the head does not chase its own lag.
4. It solves the head's pitch and yaw, turns them into the body's yaw and six motor angles, and
   moves at most 120 degrees per second.
5. With nobody to look at for 3 s, the head drifts back to looking ahead.

A person who paces in front of the robot is followed to within a degree, a quarter to a third of a
second late: the camera pipeline's latency, then the motors'.

## Try each part alone

| Command | What it does |
|---|---|
| `uv run lune-sim` | The simulation alone. `--viewer` opens Genesis' viewer. |
| `uv run lune robot --profile config/reachy_mini_sim` | Sliders for each joint, and the head camera. |
| `uv run lune head --profile config/reachy_mini_sim` | The head controller alone. Pair with `lune robot` to drive the head's pose. |
| `uv run npc walk` | Paces a person across the robot's view, to watch the head follow. |
| `uv run npc start` | Starts the scenario of a running `lune-sim`, when no agent does. |
| `uv run lune see --profile config/reachy_mini_sim` | Lune's vision through the robot's eyes. |

Start `lune-sim` first for all but the first.

## How the pieces talk

The simulation is a separate process. It serves the robot's topics over
[kickmsg](https://pypi.org/project/kickmsg/), a lock-free shared-memory pub/sub, so any process of
the machine reads the joints and the camera, and sends position targets, without copying a frame.

| Topic | Kind | Content |
|---|---|---|
| `joint_state` | Published by the robot, 100 Hz | Position and velocity of each actuated joint |
| `camera` | Published by the robot, 30 Hz | The head camera's frame, 1280 by 720 |
| `joint_command` | Mailbox of the robot | Position targets |
| `head_target`, `gaze_target` | Mailboxes of the head controller | A head pose, or a point to look at |
| `camera_pose` | Published by the head controller | Where the camera is in the base frame |

The agent knows nothing of scenarios. It publishes each sentence it starts and each reply it
ends on a `robot_speech` topic, and the scenario's people read it to wait for their turn.

<div class="in-the-literature" markdown>

## In the literature

- **Joint attention and gaze.** Section 6.2.1 of the HRI textbook explains why a robot that looks
  where people look, and at whoever speaks, feels attentive. Mutlu et al. (2009) used a robot's gaze
  to decide who speaks next in a group.
- **Spatial interaction.** Section 5.2 covers where a robot should stand and how it should
  approach. Milo does not move, so its distances are the people's choice.
- **Anthropomorphism and design.** Sections 4.2 and 8.2 explain why a head and two antennas are
  enough for people to attribute attention to a robot.

</div>

## Go deeper

[Simulated robot](../design/ARCHITECTURE.md#simulated-robot) in the design notes covers the servo
model, the clock the simulation publishes on, the Stewart platform's kinematics and the avatars.
The proposal [people that move in the simulation](../design/AVATAR_ANIMATION.md) tells how the
people were made to move.
