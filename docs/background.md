# Research background

Lune puts into practice ideas from the research on human-robot interaction. The best single map of
that field is the open textbook [Introduction to Human-Robot Interaction](https://www.human-robot-interaction.org/).
This page tells which parts of the book each feature of Lune touches, so that you can read further
on the topic that interests you.

Each feature page also ends with an *In the literature* section, with the details.

## From feature to chapter

| Feature | What Lune does | Where to read about it |
|---|---|---|
| [Turn-taking](features/hearing.md) | Waits for a finished sentence, not for a silence. Lets you cut in. | Section 7.4 on dialogue and turn-taking, 7.4.1 on response timing. Sacks, Schegloff and Jefferson (1974), Skantze (2021). |
| [Speech recognition](features/hearing.md) | Writes down what was said, on the machine. | Section 7.2, with 7.2.2 and 7.2.4. |
| [Speech production](features/speaking.md) | Speaks the first sentence while the next is written. | Sections 7.5 and 7.4.1. Baumann and Schlangen (2012) on incremental processing. |
| [Cascade or speech-to-speech](why-a-cascade.md) | Chains small models, and can edit the text between them. | Section 7.4.1. Kyutai's Moshi. |
| [Perceiving people](features/seeing.md) | Finds, follows and recognizes faces and bodies. | Section 5.2 on perceiving people. |
| [Gaze](features/seeing.md) | Reads where people look, and looks at whoever draws the attention. | Section 6.2.1 on gaze. Mutlu et al. (2009, 2012). |
| [Nonverbal cues](features/seeing.md) | Reads gaze, head pose, expression and hands. | Sections 6.3.1 and 9.3.2. |
| [Space and attention in the simulation](usage/reachy-sim.md) | A robot that does not move, but turns its head. | Sections 5.2, 4.2 and 8.2 on spatial interaction and on how design shapes what people attribute to a robot. |

## What is not covered by the book

Some parts of Lune answer an engineering question that the book leaves open:

- **Who may give the robot orders.** Permissions live in code, so a persuasive stranger cannot talk
  the model into them. The [design notes](design/ARCHITECTURE.md) explain the roles.
- **A fully local stack.** Every model runs on one machine, with no cloud service in the loop.
- **Long-running body actions as tool calls.** A task that takes minutes is supervised without
  blocking the conversation.

## Read the book

[Introduction to Human-Robot Interaction](https://www.human-robot-interaction.org/) is free to read
online.

The book changes as the field does. If a section number here no longer matches, search the table of
contents for the topic's name.
