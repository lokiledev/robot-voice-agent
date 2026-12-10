# Features

Each feature has a command to run it alone, so that you can check it by ear or by eye before it
joins the loop. Every page follows the same path: try it, see how it works, follow an example,
tune it.

## Senses and expression

<div class="grid cards" markdown>

-   :material-microphone: **[Hearing](hearing.md)**

    ---

    Finds speech, decides when you have finished, and writes down what you said.

    `lune listen`

-   :material-account-voice: **[Speaking](speaking.md)**

    ---

    Says the reply sentence by sentence, and stops when you talk over it.

    `lune say`

-   :material-face-recognition: **[Seeing](seeing.md)**

    ---

    Finds, follows and recognizes faces. Reads gaze, expression, bodies and depth.

    `lune see`

</div>

## Where senses meet

These parts put several senses together. Their pages are still to come. The
[design notes](../design/ARCHITECTURE.md) describe each in the meantime.

| Feature | What it answers | Try it | Read |
|---|---|---|---|
| Active speaker | Which face is talking, from lips and sound together | `lune sense` | [Vision](../design/ARCHITECTURE.md#vision) |
| Direction of arrival | Where does the speech come from | `lune doa` | [Interaction](../design/ARCHITECTURE.md#interaction) |
| Visual attention | Which face or hand is worth looking at | `lune see` | [Visual attention](../design/ARCHITECTURE.md#visual-attention) |
| Engagement and addressee | Who pays attention to the robot, and who was talked to | `lune listen --camera` | [Interaction](../design/ARCHITECTURE.md#interaction) |

## Thinking and acting

| Feature | What it answers | Try it | Read |
|---|---|---|---|
| Dialogue and tools | What to say, and which tool to call | `lune llm`, `lune text` | [Agent loop and tools](../design/ARCHITECTURE.md#agent-loop-and-tools) |
| Robot actions | How a body skill runs in the background and ends | `lune-mock --interactive` | [Robot API](../design/ARCHITECTURE.md#robot-api) |
| People and permissions | Who is known, and who may give orders | `lune people` | [Agent loop and tools](../design/ARCHITECTURE.md#agent-loop-and-tools) |
| Head and gaze | How the head follows the attention | `lune head` | [Simulated robot](../design/ARCHITECTURE.md#simulated-robot) |
| Session page and recordings | What the robot saw, heard and did | `lune --ui`, `lune rerun` | [Session page](../design/ARCHITECTURE.md#session-page) |

## Further reading

Each page ends with a section on the research the feature rests on, with pointers to the
chapters of the [HRI textbook](https://www.human-robot-interaction.org/). The
[research background](../background.md) collects them in one table.
