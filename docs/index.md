---
title: Lune
hide:
  - navigation
  - toc
---

<div class="lune-hero" markdown>
<img class="banner" src="media/lune-banner.svg" alt="Lune">

<p class="tagline">A fully local, multimodal agent for a humanoid robot, that knows who may give it orders.</p>
</div>

Lune hears and sees the people around it, answers out loud in under a second, and acts through the
robot's skills, but only for the people it recognizes and trusts. Every model runs on one PC with
one GPU. No cloud, no account, no video or audio leaving the machine.

![The session page during a conversation: the camera with the recognized speaker, the robot's actions and the dialogue](media/demo.gif)

*The session page, live. While a VLA task holds the body, the operator asks for the next job and
Lune answers, its gaze on the speaker.*

## Where do you want to start?

<div class="grid cards" markdown>

-   :material-rocket-launch: **Run it**

    ---

    Install Lune, then bring its parts up one at a time: a voice, ears, eyes, and finally the
    whole conversation.

    [:octicons-arrow-right-24: Get started](get-started/index.md)

-   :material-map-outline: **See how it fits together**

    ---

    One map of every part, from the microphone and the camera to the robot's body. Click a block
    to go deeper.

    [:octicons-arrow-right-24: The map](overview.md)

-   :material-puzzle-outline: **Learn the features**

    ---

    Hearing, speaking, seeing and more. Each page has a command to try and an example to follow.

    [:octicons-arrow-right-24: Features](features/index.md)

-   :material-robot-outline: **Pick a way to use it**

    ---

    Lune as an assistant in a computer with a camera and a microphone, or Milo, a simulated Reachy
    Mini that looks at the people in its room.

    [:octicons-arrow-right-24: Two ways to use it](usage/index.md)

</div>

## What makes it different

- **Everything runs locally.** The language model, speech recognition, speech synthesis,
  turn-taking and face recognition share one GPU.
- **It hears and sees.** Voice and camera feed the same agent. Lune knows who is in front of it,
  who said what, and whether it was said to the robot.
- **It knows who may give orders.** Anyone can talk to it. Only operators it recognizes can set the
  robot in motion. The rules are enforced in code, so a confused LLM cannot get around them.
- **Conversation that feels live.** The first word comes about 0.8 seconds after you stop talking.
  Talk over Lune and it stops to listen.
- **Every robot skill is a tool call that runs in the background.** Lune keeps talking while its
  body works, and knows which actions cannot run together.
- **You can watch it think.** A session page shows the camera, the conversation and every tool
  call. Each session is also recorded for replay in [rerun](https://rerun.io).

## Read it in order

1. [Get started](get-started/index.md) installs it and runs each part on its own.
2. [How it fits together](overview.md) gives you the map.
3. [Features](features/index.md) explains each part with an example.
4. [Two ways to use it](usage/index.md) puts the parts to work.
5. [Research background](background.md) relates each part to the human-robot interaction
   literature.
6. [Design notes](design/index.md) hold the full architecture, the roadmap and the reasons behind
   each choice.
