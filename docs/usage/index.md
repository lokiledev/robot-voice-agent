# Two ways to use it

The same parts make two very different robots. What changes is the **profile**: a directory that
holds the robot's story and the machine it runs on.

<div class="grid cards" markdown>

-   :material-monitor-account: **Lune, an assistant in a computer**

    ---

    A camera, a microphone array and a voice. No body. It talks, knows who is there, and
    can be given the skills of a humanoid: a VLA policy, walking and gestures.

    `uv run lune`

    [:octicons-arrow-right-24: Lune as an assistant](lune-agent.md)

-   :material-robot-happy-outline: **Milo, a simulated Reachy Mini**

    ---

    A small desktop robot in Genesis, with people to look at. It sees through its head camera
    and its head follows whoever draws its attention.

    `uv run lune --profile config/reachy_mini_sim`

    [:octicons-arrow-right-24: The Reachy simulation](reachy-sim.md)

</div>

## What a profile is

A profile is a directory of YAML files under `config/`.

| File | Says | Changes |
|---|---|---|
| `character.yaml` | Name, personality, how it speaks | What the LLM is told to be |
| `environment.yaml` | Where it is, what and who is around | What it knows of its place |
| `capabilities.yaml` | Its body, skills, animations and limits | Which tools exist at all |
| `runtime.yaml` | Models, devices, thresholds, paths | The machine |
| `sim.yaml` | The simulation, when there is one | What happens around the robot |

The first three are rendered into the system prompt. See it with `uv run lune prompt --profile
config/reachy_mini_sim`.

A profile's `runtime.yaml` can start with `extends: ../default` and hold only what differs. A
mapping changes the keys it names and keeps the rest. A list, a value, a `null`, or a mapping of
another `kind`, replaces what was there.

### Capabilities decide the tools

The agent offers only the tools a body has. Without skills, no task tools. Without walking, no
`go_to_location` or `go_to_human`, and the system prompt leaves out what they would explain. A
call to a tool the body does not have is refused.

| Profile | Body | Skills | Walks | Animations |
|---|---|---|---|---|
| `config/default` | None, a computer | None | No | None |
| `config/thor` | A humanoid | Those of its VLA | Yes | Yes |
| `config/reachy_mini_sim` | A head, a base and two antennas | None | No | Six, such as `nod` and `happy_dance` |

## Which one for me?

- You have a real GPU, a webcam and a microphone: start with **Lune as an assistant**.
- You want to see a robot's head follow people, or test without a camera: use the **simulation**.
- You have a humanoid to drive: copy `config/thor`, and point `vla` and `body` at its API. See the
  [robot API](../design/ARCHITECTURE.md#robot-api).
