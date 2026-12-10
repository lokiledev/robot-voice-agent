# Seeing

Seeing turns camera frames into people: who they are, where they are, where they look, and what
their bodies do. It runs at the camera's pace, up to 30 frames per second, and everything stays on
this machine. By the end of this page you will know what each part of the debug window shows, and
how a stranger becomes someone Lune knows.

## Try it

```bash
uv run lune see
```

A window opens with the camera and a box around each face. Press `n` to type a name for the nearest
face in the terminal, and `q` to quit.

![The debug window of lune see: the camera with tracked faces, skeletons and gaze, beside it the attention plot, and under it a timeline per person](../media/see-sim.png)

*The debug window, on the simulated robot's camera. Top left, the camera with the overlay: a box,
a track number, a gaze arrow and an engagement score per face. Top right, the attention's plot.
Underneath, a row per person with timelines of engagement, speech and looking at the robot, and
of their eyes and mouth. With a depth model, the depth appears beside the camera.*

No webcam? Use a video file, or the simulated robot's eyes:

```bash
uv run lune listen --replay clip.mp4 --show-debug-ui
uv run lune see --profile config/reachy_mini_sim   # start lune-sim first
```

## A face, from first sight to being known

![A face enters the view, is confirmed, named, lost and recognized again](../media/tracking.gif)

Follow the animation, then read what each step does.

1. **Detect.** YuNet finds faces in about 6 ms on the whole frame. Faces too small to be close are
   ignored: under 12 % of the frame's height with the webcam, 6 % with the simulated robot's wide
   camera. Both mean about 1.8 m.
2. **Track.** A face keeps its track number across frames, by box overlap, or by moving slowly
   enough, or after a longer move or an occlusion, by its embedding. A new track is confirmed
   after 0.5 s in view, and has left after 2 s out of view. The LLM hears of people when they
   engage, not when a face is detected.
3. **Embed.** SFace turns the face into 128 numbers. A new track gets one at once, then one every
   second until it is recognized.
4. **Recognize.** A track is someone when its embeddings match that person's closely enough and
   clearly better than anyone else's. Once recognized, it keeps its person while it lives, and the
   embedder rests.
5. **Remember.** Names and faces live in a small database. Embeddings, operators and admins refer to
   anonymous ids, and **no image is stored**.

### Example

On a fresh robot, Ben walks in.

| Time | What happens |
|---|---|
| 0.5 s | The face is confirmed after half a second in view. Its label reads `?`. |
| 1.2 s | Ben looks at the robot and is **engaged**. Only now does the LLM hear of him, with an order to greet him. |
| 4.0 s | Ben says "I'm Ben." The LLM calls `remember_person`. The label becomes `Ben`. |
| 8.0 s | Ben leaves. Two seconds later the track has left. |
| 13 s | Ben comes back. A new track is recognized at once. Lune does not ask again, nor greet him again within five minutes. |

Because the database is empty on a fresh robot, Ben is also its first operator. See
[People and permissions](../design/ARCHITECTURE.md#agent-loop-and-tools).

## What else it reads

Everything below runs on the faces found above, on the same GPU.

| What | How | What it is for |
|---|---|---|
| **Face mesh and blendshapes** | MediaPipe, 478 points | How open the eyes and mouth are |
| **Gaze** | L2CS-Net, on the face as a virtual camera turned to look at it would see it | Does this person look at the robot |
| **Expression** | A ViT fine-tuned on FER2013, seven expressions | Shown in the debug window |
| **Lips moving** | Spread of the gap between the lips over 0.4 s | A first guess at who speaks |
| **Skeletons and hands** | YOLOX finds people, RTMW places 133 keypoints. The upper body and both hands are kept | Gestures: a wave, a handshake |
| **Depth** | Depth Anything 3 Metric-Large, scaled by the camera's intrinsics | Faces and hands placed in 3D, in meters |

### Eye contact, with a margin

Gaze is noisy, so eye contact starts under 12 degrees from the camera and ends over 18, and the angle
is the median of the last 0.4 s. A blink or a bad frame passes, and the flag does not flicker at
the edge.

### Hands are fitted, not read from depth

Fingers are too thin for the depth model, which sees the room through them. So a small kinematic
hand, with a palm and four joints per finger, none of which can bend backwards, is fitted to the
21 keypoints in the image. It takes 5 to 7 ms per hand.

## Tune it

All in `config/default/runtime.yaml`, under `vision`:

| Key | Default | Effect |
|---|---|---|
| `detector.score_threshold` | 0.8 | Fewer false faces when higher |
| `tracker.min_face_height` | 0.12 | Smallest face to follow, as a share of the frame |
| `tracker.confirm_after_s` | 0.5 | Time in view before a face is announced |
| `tracker.leave_after_s` | 2.0 | Time out of view before it has left |
| `matching.threshold` | 0.363 | Cosine score to be someone. Lower accepts more |
| `face_features.eye_contact` | 12 / 18 | Degrees to start and end eye contact |
| `depth` | on | `null` leaves depth out, or `--no-depth` |

With `device: {kind: tensorrt}`, every vision model but YuNet runs as an fp16 engine, built on first
use. The whole stack takes 2.8 GB of GPU memory.

<div class="in-the-literature" markdown>

## In the literature

- **Perceiving people.** Section 5.2 of the HRI textbook explains that a robot must first locate
  and track the people near it, with cameras and depth, before it can behave properly around them.
- **Gaze.** Section 6.2.1 reviews what gaze does in conversation: it signals interest and
  understanding, manages turns and sets conversational roles (Mutlu et al., 2009 and 2012).
  Lune reads gaze to tell who looks at the robot, which feeds [engagement](../design/ARCHITECTURE.md#interaction).
- **Perceiving nonverbal cues.** Section 6.3.1 covers the robot's own perception of gestures,
  gaze and posture. Section 9.3.2 covers the perception of emotion.
- **Models.** YuNet (Wu et al., 2023), SFace (Zhong et al., 2021), MediaPipe's face mesh
  (Kartynnik et al., 2019), L2CS-Net (Abdelrahman et al., 2022), RTMW (Jiang et al., 2024) and
  Depth Anything 3.

</div>

## Go deeper

The design notes' [Vision](../design/ARCHITECTURE.md#vision) section has the whole story, including how the gaze's
crop is normalized, why hands are held an arm's length from their owner's eyes, and how the camera
monitor draws what the pipeline records without being a part of it.
