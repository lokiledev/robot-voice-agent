import asyncio
import contextlib
import math
import os
import signal
import sys
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from contextlib import AbstractAsyncContextManager, aclosing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, assert_never
from urllib.parse import urlsplit

import cyclopts
import httpx
from loguru import logger

from rva_agent.agent import Agent
from rva_agent.prompt import render_system_prompt
from rva_agent.sentences import read_deliveries, split_sentences
from rva_agent.tools import TaskTools
from rva_app.config import RuntimeConfig, load_admins
from rva_app.doa import open_sound_directions
from rva_app.gaze import GazeOut, gaze_out
from rva_app.head import control_head
from rva_app.head_camera import PublishedCameraPoses
from rva_app.page import MergedInput, Recorders, serve_page
from rva_app.ready import notify_ready
from rva_app.robot import drive_robot
from rva_app.servers import (
    HttpProbe,
    MailboxProbe,
    Server,
    ServersUnavailableError,
    is_ready,
    require_servers,
)
from rva_app.services import Service, ServiceFailedError, run_last, services_running
from rva_app.terminal import TerminalSpeechOutput, TerminalUserInput, read_lines, write
from rva_app.voice import open_voice_input, open_voice_output, replayed_voice_input, robot_speech
from rva_attention.attention import VisualAttention
from rva_attention.config import VisualAttentionConfig
from rva_attention.follow import follow
from rva_body_client.client import HttpBodyClient
from rva_interaction.bearings import speech_bearing
from rva_interaction.input import AttributedInput
from rva_interaction.interaction import Interaction
from rva_llm.client import OpenAiLanguageModel
from rva_llm.server import llama_server_command
from rva_multimodal.config import ActiveSpeakerConfig
from rva_multimodal.light_asd import open_light_asd
from rva_observability.session import latest_recording, open_viewer, start_session
from rva_robot_client.client import RobotCamera, RobotClientConfig, RobotUnavailableError
from rva_robot_client.head import CameraPoseReader
from rva_robot_schemas.topics import HEAD_CONTROLLER_NODE, HEAD_TARGET, JOINT_COMMAND, ROBOT_NODE
from rva_robot_sim.description import install_reachy_mini
from rva_robot_sim.mjcf import read_facts
from rva_robot_sim.npc import SimulationNotRunningError, start_scenario
from rva_robot_sim.robot_speech import RobotSpeechPublisher
from rva_schemas.abc.camera import CameraPoses
from rva_schemas.abc.conversation import SpeechOutput, UserInput
from rva_schemas.abc.recorder import Recorder
from rva_schemas.abc.sound import SoundDirections
from rva_schemas.abc.speaker import SpeakerDetector
from rva_schemas.dialogue import (
    AssistantMessage,
    Message,
    NobodySeenSpeaking,
    SeenSpeaking,
    SpeechSpan,
    SystemMessage,
    TextDelta,
    TextEnd,
    ToolCall,
    ToolResultMessage,
    UserMessage,
    UserUtterance,
)
from rva_schemas.frames import StaticTransforms
from rva_schemas.observation import VisualObservation
from rva_schemas.profile import Profile
from rva_schemas.vision import UnknownTrackError
from rva_ui.media import (
    MEDIA_SERVER_ENVIRONMENT,
    MediaServerConfig,
    install_media_server,
    media_server_command,
    media_server_directory,
)
from rva_ui.server import UiServer
from rva_vision_faces.camera import Camera, FrameSource, VideoFile
from rva_vision_faces.config import (
    FaceVisionConfig,
    KeptFaces,
    RobotSource,
    SessionFaces,
    V4l2Source,
)
from rva_vision_faces.database import FaceDatabase
from rva_vision_faces.vision import FaceVision
from rva_vision_viewer.monitor import CameraMonitor
from rva_vla_client.client import HttpVlaClient
from rva_voice_audio.devices import Microphone
from rva_voice_respeaker.control import ReSpeakerUnavailableError

app = cyclopts.App(
    name="lune",
    help="Lune, a local voice and vision agent for a humanoid robot. Without a command, runs\n    everything; the commands try each part on its own.",
)

type ProfileDir = Annotated[Path, cyclopts.Parameter(help="Robot profile directory.")]
_DEFAULT_PROFILE = Path("config/default")
_WINDOW_SIZE: Final = (960, 540)
_AGENT_STARTUP_S: Final = 900.0
"""How long the agent may take to be ready under `lune`: the first time, the vision models'
TensorRT engines are built."""
"""Size of the camera image in the debug window."""
_DOA_PRINT_S: Final = 0.25
"""How often `lune doa` prints where speech comes from, at most."""
_SESSION_FACES: Final = "faces.sqlite3"
"""In a session's directory, when the profile keeps faces per session."""


@app.command
def prompt(*, profile: ProfileDir = _DEFAULT_PROFILE, camera: bool = True) -> None:
    """Print the system prompt rendered from a profile.

    Args:
        profile: Robot profile directory.
        camera: Include what the robot is told about the people it sees.
    """
    write(render_system_prompt(Profile.load(profile), vision=camera))


@app.command
def serve_llm(*, profile: ProfileDir = _DEFAULT_PROFILE) -> None:
    """Run llama-server in the foreground with the profile's settings."""
    command = llama_server_command(RuntimeConfig.load(profile).llm_server)
    os.execv(command[0], command)


@app.command
def serve_video(*, profile: ProfileDir = _DEFAULT_PROFILE) -> None:
    """Run MediaMTX in the foreground, to show the camera on the session page.

    It is downloaded from its GitHub releases on first use.
    """
    config = RuntimeConfig.load(profile).media_server
    command = media_server_command(_media_server_executable(config))
    # It writes a self-signed certificate where it runs.
    os.chdir(media_server_directory(config))
    os.execve(command[0], command, {**os.environ, **MEDIA_SERVER_ENVIRONMENT})


@app.default
def everything(
    *,
    profile: ProfileDir = _DEFAULT_PROFILE,
    text: bool = False,
    camera: bool = True,
    open_rerun: bool = False,
    show_debug_ui: bool = False,
    video: bool = True,
    depth: bool = True,
    scenario: str | None = None,
    open_sim_viewer: bool = False,
) -> None:
    """Run everything: the servers the agent needs, then the agent with its session page.

    Starts the LLM server, the mock robot and, with the camera, MediaMTX, unless they already
    run, and the simulation for a simulated robot, which must not run already. Their output goes
    to `servers/` in the captures directory, and they stop with the agent.

    Args:
        profile: Robot profile directory.
        text: Type to the robot instead of talking.
        camera: Watch for people with the camera.
        open_rerun: Open a rerun viewer, and stream the recording to it.
        show_debug_ui: Also show the camera with the tracked faces in a window.
        video: Record the camera frames and their depth with the session, to replay them in rerun;
            `--no-video` leaves them out.
        depth: Estimate the camera's depth, if the profile has a depth model.
        scenario: What happens around the simulated robot, instead of the profile's `sim.yaml`
            scenario: one of `rva_robot_sim.scenarios.SCENARIOS`, e.g. `greeting_as_ben`.
        open_sim_viewer: Open Genesis' viewer of the simulation, to watch the robot and the
            people from outside: `lune-sim --viewer`.
    """
    _run(
        _up(
            profile,
            text,
            camera,
            open_rerun,
            show_debug_ui,
            video,
            depth,
            scenario,
            open_sim_viewer,
        )
    )


@app.command
def llm(*, profile: ProfileDir = _DEFAULT_PROFILE, system_prompt: bool = True) -> None:
    """Chat with the LLM alone: tool calls are shown, not run.

    Args:
        profile: Robot profile directory.
        system_prompt: Send the agent's system prompt and tools.
    """
    _run(_chat_with_llm(profile, system_prompt))


@app.command
def text(
    *,
    profile: ProfileDir = _DEFAULT_PROFILE,
    open_rerun: bool = False,
    camera: bool = True,
    show_debug_ui: bool = False,
    video: bool = True,
    ui: bool = False,
    depth: bool = True,
) -> None:
    """Run the agent in the terminal: type to talk, read its replies. Needs the LLM and VLA servers.

    Args:
        profile: Robot profile directory.
        open_rerun: Open a rerun viewer, and stream the recording to it.
        camera: Watch for people with the camera.
        show_debug_ui: Also show the camera with the tracked faces in a window.
        video: Record the camera frames and their depth with the session, to replay them in rerun;
            `--no-video` leaves them out.
        ui: Show the session on a web page, where you can type too. The camera needs MediaMTX.
        depth: Estimate the camera's depth, if the profile has a depth model.
    """
    _run(_run_text_agent(profile, open_rerun, camera, show_debug_ui, video, ui, depth))


@app.command
def listen(
    *,
    profile: ProfileDir = _DEFAULT_PROFILE,
    open_rerun: bool = False,
    camera: bool = False,
    replay: Path | None = None,
    show_debug_ui: bool = False,
) -> None:
    """Print what the microphone hears, turn by turn: VAD, end of turn and ASR, without the agent.

    Args:
        profile: Robot profile directory.
        open_rerun: Open a rerun viewer, and stream the recording to it, with the VAD probability.
        camera: Also print which face in view said each turn, from its lips and the sound, and
            whether to the robot.
        replay: A video file to watch and hear in place of the camera and the microphone, at
            its own pace, as with `camera`; it stops when the file ends.
        show_debug_ui: With `camera` or `replay`, also show the camera with the tracked faces in a window.
    """
    if replay is not None and not replay.is_file():
        raise SystemExit(f"{replay} is not a file")
    _run(_listen(profile, open_rerun, camera or replay is not None, replay, show_debug_ui))


@app.command
def doa(*, profile: ProfileDir = _DEFAULT_PROFILE, open_rerun: bool = False) -> None:
    """Print where the reSpeaker array hears speech from, without the agent.

    Four times a second while it hears speech: the azimuth in the array's frame, and the bearing
    from the camera that the profile's transform gives it, to check or calibrate the transform.

    Args:
        profile: Robot profile directory.
        open_rerun: Open a rerun viewer, and stream the recording to it, with each beam's
            azimuth and speech energy.
    """
    _run(_print_doa(profile, open_rerun))


@app.command
def say(*, profile: ProfileDir = _DEFAULT_PROFILE, voice: str | None = None) -> None:
    """Speak each line typed, sentence by sentence, with the deliveries its tags set.

    "[excited] We won! [sad] Then it rained." says each sentence as the LLM would have it.

    Args:
        profile: Robot profile directory.
        voice: Voice to try instead of the profile's, of its synthesizer: e.g. Hadley or Micah
            for Phonon, af_heart or bf_emma for Kokoro.
    """
    asyncio.run(_say(profile, voice))


@app.command
def run(
    *,
    profile: ProfileDir = _DEFAULT_PROFILE,
    open_rerun: bool = False,
    camera: bool = True,
    show_debug_ui: bool = False,
    video: bool = True,
    ui: bool = False,
    depth: bool = True,
) -> None:
    """Run the voice agent. Needs the LLM and VLA servers.

    Args:
        profile: Robot profile directory.
        open_rerun: Open a rerun viewer, and stream the recording to it.
        camera: Watch for people with the camera.
        show_debug_ui: Also show the camera with the tracked faces in a window.
        video: Record the camera frames and their depth with the session, to replay them in rerun;
            `--no-video` leaves them out.
        ui: Show the session on a web page, where you can type too. The camera needs MediaMTX.
        depth: Estimate the camera's depth, if the profile has a depth model.
    """
    _run(_run_voice_agent(profile, open_rerun, camera, show_debug_ui, video, ui, depth))


def _run(main: Coroutine[object, object, None]) -> None:
    try:
        asyncio.run(main)
    except (
        ServersUnavailableError,
        ServiceFailedError,
        RobotUnavailableError,
        ReSpeakerUnavailableError,
        SimulationNotRunningError,
    ) as error:
        sys.stderr.write(f"{error}\n")
        raise SystemExit(1) from error


async def _up(
    profile_dir: Path,
    text: bool,
    camera: bool,
    open_rerun: bool,
    show_debug_ui: bool,
    video: bool,
    depth: bool,
    scenario: str | None,
    open_sim_viewer: bool,
) -> None:
    """Launch everything, one after the other, each once the one before is ready.

    The rerun viewer, the servers, then the agent in a process of its own, sharing the terminal.
    Once the agent is ready, its camera's first frame seen, the simulation's scenario starts.

    Raises:
        SystemExit: With the agent's code, if it fails.
    """
    config = RuntimeConfig.load(profile_dir)
    if (scenario is not None or open_sim_viewer) and config.robot is None:
        raise SystemExit(
            f"--scenario and --open-sim-viewer are for a simulated robot, which {profile_dir} has not"
        )
    # lune starts its own simulation: one running already plays a scenario it cannot know.
    if config.robot is not None and await is_ready(_robot_server(config.robot)):
        raise SystemExit(
            f"A simulation is running already in kickmsg namespace {config.robot.namespace!r}:"
            " stop it first"
        )
    # First, so any process, the simulation too, can stream to it from its start.
    if open_rerun:
        logger.info("Opening the rerun viewer")
        await asyncio.to_thread(open_viewer)
    logs = config.observability.captures_dir.expanduser() / "servers"
    services = _services(config, profile_dir, camera, scenario, open_sim_viewer, open_rerun)
    async with services_running(services, logs):
        agent = _agent_command(profile_dir, text, camera, open_rerun, show_debug_ui, video, depth)
        code = await run_last("The agent", agent, _AGENT_STARTUP_S, lambda: _on_agent_up(config))
    if code != 0:
        raise SystemExit(code)


def _agent_command(
    profile_dir: Path,
    text: bool,
    camera: bool,
    open_rerun: bool,
    show_debug_ui: bool,
    video: bool,
    depth: bool,
) -> list[str]:
    """`lune run` or `lune text` with the session page, as `lune` was asked to run it."""
    flags = {
        "--no-camera": not camera,
        "--open-rerun": open_rerun,
        "--show-debug-ui": show_debug_ui,
        "--no-video": not video,
        "--no-depth": not depth,
    }
    lune = Path(sys.executable).with_name("lune")
    command = [str(lune), "text" if text else "run", "--profile", str(profile_dir), "--ui"]
    return command + [flag for flag, given in flags.items() if given]


def _on_agent_up(config: RuntimeConfig) -> None:
    write(f"Session page: http://{config.ui.host}:{config.ui.port}\n")
    if config.robot is not None:
        # The simulation's people idle until now, so the scenario does not play to nobody.
        start_scenario(config.robot.namespace, "lune")


def _services(
    config: RuntimeConfig,
    profile_dir: Path,
    camera: bool,
    scenario: str | None,
    sim_viewer: bool,
    open_rerun: bool,
) -> list[Service]:
    """The servers `lune` runs.

    MediaMTX only for the camera, the simulation for a robot, playing `scenario` if given, with
    Genesis' viewer if `sim_viewer`, and its head controller if it has one, streaming its
    telemetry to the rerun viewer if `open_rerun`. The caller makes sure no simulation runs already.
    """
    llm = config.llm_server
    robot = urlsplit(str(config.vla.base_url))
    assert robot.hostname is not None and robot.port is not None, "validated as an HTTP URL"
    mock = Path(sys.executable).with_name("lune-mock")
    services = [
        Service(
            # Its health check fails until the model is loaded, unlike its other routes.
            server=Server(
                name="LLM server",
                probe=HttpProbe(url=f"http://{llm.host}:{llm.port}/health", ready_when="succeeds"),
                how_to_start="start it with `uv run lune serve-llm`",
            ),
            command=lambda: llama_server_command(llm),
            notifies=False,
            environment={},
            directory=None,
            startup_s=300,
        ),
        Service(
            server=_body_server(config),
            command=lambda: [str(mock), "--host", robot.hostname, "--port", str(robot.port)],
            notifies=False,
            environment={},
            directory=None,
            startup_s=30,
        ),
    ]
    if camera:
        services.append(
            Service(
                server=_media_server(config),
                command=lambda: media_server_command(_media_server_executable(config.media_server)),
                notifies=False,
                environment=MEDIA_SERVER_ENVIRONMENT,
                # It writes a self-signed certificate where it runs.
                directory=media_server_directory(config.media_server),
                startup_s=30,
            )
        )
    if config.robot is not None:
        sim = Path(sys.executable).with_name("lune-sim")
        services.append(
            Service(
                server=_robot_server(config.robot),
                command=lambda: [
                    str(sim),
                    "--profile",
                    str(profile_dir),
                    *(["--scenario", scenario] if scenario is not None else []),
                    *(["--viewer"] if sim_viewer else []),
                ],
                notifies=True,
                environment={},
                directory=None,
                # The robot's description downloads and Genesis compiles its kernels, the first
                # time.
                startup_s=300,
            )
        )
    if config.head_controller is not None:
        assert config.robot is not None, "validated with the runtime config"
        lune = Path(sys.executable).with_name("lune")
        services.append(
            Service(
                # Started after the robot, which it drives: services start one after the other.
                server=_head_controller_server(config.robot),
                command=lambda: [
                    str(lune),
                    "head",
                    "--profile",
                    str(profile_dir),
                    *(["--open-rerun"] if open_rerun else []),
                ],
                notifies=True,
                environment={},
                directory=None,
                startup_s=60,
            )
        )
    return services


def _media_server_executable(config: MediaServerConfig) -> Path:
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        return install_media_server(config, client)


def _llm_server(config: RuntimeConfig) -> Server:
    return Server(
        name="LLM server",
        probe=HttpProbe(url=f"{config.llm.base_url}", ready_when="answers"),
        how_to_start="start it with `uv run lune serve-llm`",
    )


def _vla_server(config: RuntimeConfig) -> Server:
    return Server(
        name="VLA",
        probe=HttpProbe(url=f"{config.vla.base_url}", ready_when="answers"),
        how_to_start="start the mock with `uv run lune-mock --interactive`, or set vla.base_url in runtime.yaml",
    )


def _body_server(config: RuntimeConfig) -> Server:
    return Server(
        name="Body API",
        probe=HttpProbe(
            url=f"{str(config.body.base_url).rstrip('/')}/body/state", ready_when="route_exists"
        ),
        how_to_start="start the mock with `uv run lune-mock --interactive`; a mock started"
        " before the body API existed must be restarted",
    )


def _media_server(config: RuntimeConfig) -> Server:
    return Server(
        name="MediaMTX",
        probe=HttpProbe(url=config.ui.video_page, ready_when="answers"),
        how_to_start="start it with `uv run lune serve-video`, or run with --no-camera",
    )


def _agent_servers(config: RuntimeConfig, camera: bool, streamed: bool) -> list[Server]:
    """The servers the agent needs; MediaMTX too if the camera is `streamed`."""
    servers = [_llm_server(config), _vla_server(config), _body_server(config)]
    if camera:
        servers += _camera_servers(config)
    return [*servers, _media_server(config)] if streamed else servers


def _camera_servers(config: RuntimeConfig) -> list[Server]:
    """The robot, if the camera is its own."""
    match config.vision.camera.source:
        case V4l2Source():
            return []
        case RobotSource():
            assert config.robot is not None, "validated with the runtime config"
            return [_robot_server(config.robot)]
        case _:
            assert_never(config.vision.camera.source)


def _robot_server(config: RobotClientConfig) -> Server:
    return Server(
        name="Robot",
        probe=MailboxProbe(namespace=config.namespace, node=ROBOT_NODE, mailbox=JOINT_COMMAND),
        how_to_start="start the simulation with `uv run lune-sim --profile <profile>`",
    )


def _head_controller_server(config: RobotClientConfig) -> Server:
    return Server(
        name="Head controller",
        probe=MailboxProbe(
            namespace=config.namespace, node=HEAD_CONTROLLER_NODE, mailbox=HEAD_TARGET
        ),
        how_to_start="start it with `uv run lune head --profile <profile>`",
    )


def _page(
    config: RuntimeConfig, ui: bool, camera: bool
) -> AbstractAsyncContextManager[UiServer | None]:
    if not ui:
        return contextlib.nullcontext(None)
    return serve_page(config.ui, config.ui.video_page if camera else None)


def _recorder(session: Recorder, *others: Recorder | None) -> Recorder:
    """`session`, and those of `others` there are."""
    there = [recorder for recorder in others if recorder is not None]
    return session if not there else Recorders(session, *there)


def _speech_topic(config: RuntimeConfig) -> RobotSpeechPublisher | None:
    """Tells a simulated robot's scenario what the robot says, for its people to wait on."""
    return None if config.robot is None else RobotSpeechPublisher(config.robot.namespace)


def _typed_too(user_input: UserInput, page: UiServer | None) -> UserInput:
    """`user_input`, and the lines typed on the page if any."""
    return user_input if page is None else MergedInput(user_input, page)


async def _listen(
    profile_dir: Path, viewer: bool, camera: bool, replay: Path | None, show: bool
) -> None:
    config = RuntimeConfig.load(profile_dir)
    session = start_session(config.observability, "listen", viewer=viewer, console_level="WARNING")
    monitor = _monitor(config, camera, show, stream=False, on_key=None)
    recorder = _recorder(session.recorder, None, monitor)
    # Nothing is played here, so the robot never speaks and no transcript is an echo.
    silent = robot_speech(config.audio)
    if camera and config.active_speaker is None:
        raise SystemExit(f"{profile_dir / 'runtime.yaml'} has no active_speaker to tell who speaks")
    active_speaker = config.active_speaker if camera else None
    speaker = await _speaker(active_speaker)
    interaction = (
        None
        if active_speaker is None
        else Interaction(config.interaction, active_speaker.delay_s, _transforms(config), recorder)
    )
    split = _whole if interaction is None else interaction.split
    # A replayed file's sound starts with its first image.
    started = threading.Event()
    async with contextlib.AsyncExitStack() as stack:
        voice = (
            await stack.enter_async_context(
                open_voice_input(
                    config.audio, config.asr, recorder, silent, _heard, _anyone, split, speaker
                )
            )
            if replay is None
            else await replayed_voice_input(
                replay, started, config.audio, config.asr, recorder, silent, _heard, split, speaker
            )
        )
        write("Listening. Ctrl+C to stop.\n")
        if interaction is None:
            await _print_heard(voice)
            return
        # The array hears the room now, not the file's.
        doa = await stack.enter_async_context(_doa(config, recorder, listening=replay is None))
        vision = await asyncio.to_thread(
            _face_vision,
            config,
            session.directory,
            recorder,
            False,
            depth=True,
            speaker=speaker,
            replay=None if replay is None else (replay, started),
        )
        await _with_vision(
            _print_heard(AttributedInput(voice, interaction)),
            vision,
            monitor,
            config.attention,
            gaze_out(config),
            interaction,
            doa,
            recorder,
            None,
        )


def _heard() -> None:
    write("… ")


def _whole(speech: SpeechSpan) -> tuple[SpeechSpan, ...]:
    """A turn in one piece, where nothing tells who speaks."""
    return (speech,)


def _anyone() -> bool:
    """Whose speech may stop the robot's, where nobody is told apart."""
    return True


async def _print_heard(user_input: UserInput) -> None:
    async for utterance in user_input.utterances():
        delay_ms = (datetime.now(UTC) - utterance.ended_at).total_seconds() * 1000
        match utterance.speaker:
            case None:
                who = ""
            case SeenSpeaking(track_id=track_id, person=person, to_robot=to_robot):
                name = "unknown person" if person is None else person.name
                to = "to the robot" if to_robot else "not to the robot"
                who = f"[{name}, track {track_id}, {to}] "
            case NobodySeenSpeaking():
                who = "[nobody seen speaking] "
            case _:
                assert_never(utterance.speaker)
        write(f"{who}{utterance.text}  [{delay_ms:.0f} ms after the end of the turn]\n")


async def _print_doa(profile_dir: Path, viewer: bool) -> None:
    config = RuntimeConfig.load(profile_dir)
    if config.doa is None:
        raise SystemExit(f"{profile_dir / 'runtime.yaml'} has no doa")
    recorder = start_session(
        config.observability, "doa", viewer=viewer, console_level="WARNING"
    ).recorder
    camera = config.vision.camera.frame
    transforms = _transforms(config)
    async with open_sound_directions(config.doa, config.robot, recorder) as doa:
        write("Listening for where speech comes from. Ctrl+C to stop.\n")
        printed = -math.inf
        async for direction in doa.directions():
            if direction.speech_azimuth is None or direction.time - printed < _DOA_PRINT_S:
                continue
            printed = direction.time
            bearing = speech_bearing(direction, camera, transforms)
            assert bearing is not None, "speech was heard"
            side = "right" if bearing >= 0 else "left"
            write(
                f"{math.degrees(direction.speech_azimuth):6.1f}° in {direction.frame},"
                f" {abs(bearing):5.1f}° {side} of {camera}\n"
            )


async def _say(profile_dir: Path, voice_name: str | None) -> None:
    config = RuntimeConfig.load(profile_dir)
    recorder = start_session(
        config.observability, "say", viewer=False, console_level="WARNING"
    ).recorder
    tts = config.tts if voice_name is None else config.tts.model_copy(update={"voice": voice_name})
    speaking = robot_speech(config.audio)
    async with open_voice_output(config.audio, tts, speaking, recorder) as voice:
        write("Type sentences to hear them. Ctrl+D to stop.\n")
        async for line in read_lines():
            started = time.perf_counter()
            spoken = await voice.say(read_deliveries(split_sentences(_one(line))), lambda: True)
            write(f"[{(time.perf_counter() - started):.1f} s] {spoken.text}\n")


async def _run_voice_agent(
    profile_dir: Path,
    viewer: bool,
    camera: bool,
    show: bool,
    video: bool,
    ui: bool,
    depth: bool,
) -> None:
    profile, config = Profile.load(profile_dir), RuntimeConfig.load(profile_dir)
    await require_servers(*_agent_servers(config, camera, streamed=ui and camera))
    session = start_session(config.observability, "voice", viewer=viewer, console_level="INFO")
    speaking = robot_speech(config.audio)
    async with (
        _page(config, ui, camera) as page,
        HttpVlaClient(config.vla) as vla,
        HttpBodyClient(config.body) as body,
    ):
        monitor = _monitor(config, camera, show, stream=page is not None, on_key=None)
        recorder = _recorder(session.recorder, page, monitor, _speech_topic(config))
        speaker = await _speaker(config.active_speaker) if camera else None
        vision = (
            await asyncio.to_thread(
                _face_vision,
                config,
                session.directory,
                recorder,
                video,
                depth=depth,
                speaker=speaker,
                replay=None,
            )
            if camera
            else None
        )
        # Without an active speaker, an utterance is the face in front's, said to the robot.
        delay_s = (
            None
            if speaker is None or config.active_speaker is None
            else config.active_speaker.delay_s
        )
        interaction = (
            None
            if vision is None
            else Interaction(config.interaction, delay_s, _transforms(config), recorder)
        )
        async with (
            _doa(config, recorder, listening=speaker is not None) as doa,
            open_voice_output(config.audio, config.tts, speaking, recorder) as speech,
            open_voice_input(
                config.audio,
                config.asr,
                recorder,
                speaking,
                speech.interrupt,
                _anyone if interaction is None or delay_s is None else interaction.may_interrupt,
                _whole if interaction is None else interaction.split,
                speaker,
            ) as voice,
        ):
            await _run_agent(
                profile,
                config,
                vla,
                body,
                speech,
                recorder,
                _typed_too(voice, page),
                vision,
                monitor,
                interaction,
                doa,
            )


async def _run_agent(
    profile: Profile,
    config: RuntimeConfig,
    vla: HttpVlaClient,
    body: HttpBodyClient,
    speech: SpeechOutput,
    recorder: Recorder,
    user_input: UserInput,
    vision: FaceVision | None,
    monitor: CameraMonitor | None,
    interaction: Interaction | None,
    doa: SoundDirections | None,
) -> None:
    if interaction is not None:
        user_input = AttributedInput(user_input, interaction)
    agent = Agent(
        llm=OpenAiLanguageModel(config.llm),
        vla=vla,
        body=body,
        user_input=_captioned(user_input, vision),
        speech=speech,
        recorder=recorder,
        vision=vision,
        engagement=interaction,
        profile=profile,
        admins=load_admins(config.admins),
        config=config.agent,
    )
    await agent.warm_up()
    logger.info("{} is up", profile.character.name)
    await _with_vision(
        agent.run(),
        vision,
        monitor,
        config.attention,
        gaze_out(config),
        interaction,
        doa,
        recorder,
        # For the launcher, which starts the simulation's scenario then.
        notify_ready,
    )


async def _one(text: str) -> AsyncGenerator[str]:
    yield text


@app.command
def see(
    *,
    profile: ProfileDir = _DEFAULT_PROFILE,
    open_rerun: bool = False,
    video: bool = True,
    stream: bool = False,
    show_debug_ui: bool = True,
    depth: bool = True,
) -> None:
    """Show the camera with each tracked face, who it is and what it shows, without the agent.

    Faces coming and going are logged. Press n in the window to type a name for the nearest face in
    the terminal, q to quit.

    Args:
        profile: Robot profile directory.
        open_rerun: Open a rerun viewer, and stream the recording to it, with the per-frame timings.
        video: Record the camera frames and their depth with the session, to replay them in rerun;
            `--no-video` leaves them out.
        stream: Also publish the window's image to MediaMTX, to watch on its WebRTC page.
        show_debug_ui: Show the debug window; without it, people are only logged, recorded and
            streamed.
        depth: Estimate the camera's depth, if the profile has a depth model.
    """
    _run(_see(profile, open_rerun, video, stream, show_debug_ui, depth, listen=False))


@app.command
def sense(
    *,
    profile: ProfileDir = _DEFAULT_PROFILE,
    open_rerun: bool = False,
    video: bool = True,
    show_debug_ui: bool = True,
    depth: bool = True,
) -> None:
    """Like `see`, with the microphone too: which face speaks, from its lips and the sound.

    Camera, microphone and where they meet, as in `run`, without the agent or any server.

    Args:
        profile: Robot profile directory.
        open_rerun: Open a rerun viewer, and stream the recording to it, with the per-frame timings.
        video: Record the camera frames and their depth with the session, to replay them in rerun;
            `--no-video` leaves them out.
        show_debug_ui: Show the debug window; without it, people are only logged and recorded.
        depth: Estimate the camera's depth, if the profile has a depth model.
    """
    _run(_see(profile, open_rerun, video, False, show_debug_ui, depth, listen=True))


async def _run_text_agent(
    profile_dir: Path,
    viewer: bool,
    camera: bool,
    show: bool,
    video: bool,
    ui: bool,
    depth: bool,
) -> None:
    profile, config = Profile.load(profile_dir), RuntimeConfig.load(profile_dir)
    await require_servers(*_agent_servers(config, camera, streamed=ui and camera))
    session = start_session(config.observability, "text", viewer=viewer, console_level="WARNING")
    async with (
        _page(config, ui, camera) as page,
        HttpVlaClient(config.vla) as vla,
        HttpBodyClient(config.body) as body,
    ):
        monitor = _monitor(config, camera, show, stream=page is not None, on_key=None)
        recorder = _recorder(session.recorder, page, monitor, _speech_topic(config))
        vision = (
            await asyncio.to_thread(
                _face_vision,
                config,
                session.directory,
                recorder,
                video,
                depth=depth,
                speaker=None,
                replay=None,
            )
            if camera
            else None
        )
        await _run_agent(
            profile,
            config,
            vla,
            body,
            TerminalSpeechOutput(profile.character.name, recorder),
            recorder,
            _typed_too(TerminalUserInput(), page),
            vision,
            monitor,
            # No microphone: typed lines are the face in front's, and people still engage.
            None
            if vision is None
            else Interaction(config.interaction, None, _transforms(config), recorder),
            None,
        )


@app.command
def robot(*, profile: ProfileDir = _DEFAULT_PROFILE) -> None:
    """Drive the robot's joints with sliders and watch its head camera, without the agent.

    Start the simulated robot first with `uv run lune-sim`; close the window to quit.

    Args:
        profile: Robot profile directory.
    """
    config = RuntimeConfig.load(profile)
    if config.robot is None or config.head_controller is None:
        raise SystemExit(f"{profile / 'runtime.yaml'} has no robot, or no description of it")
    # The head controller's description is the robot's: its joints' ranges bound the sliders.
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        mjcf = install_reachy_mini(config.head_controller.description, client)
    _run(drive_robot(config.robot, read_facts(mjcf).ranges))


@app.command
def head(*, profile: ProfileDir = _DEFAULT_PROFILE, open_rerun: bool = False) -> None:
    """Run the head controller: put the robot's head at the poses it is sent, e.g. by `lune robot`.

    Start the simulated robot first with `uv run lune-sim`. Ctrl+C stops it. Its telemetry is
    recorded in rerun, in a `head` session of the captures directory: the robot as its joints put
    it, and the head's measured, sent and goal poses at each state, and the targets.

    Args:
        profile: Robot profile directory.
        open_rerun: Stream the telemetry to a rerun viewer too, opened if none is.
    """
    config = RuntimeConfig.load(profile)
    if config.head_controller is None or config.robot is None:
        raise SystemExit(f"{profile / 'runtime.yaml'} has no head controller")
    # Stopped like Ctrl+C when terminated, as a launcher does, so its mailbox is removed too: a
    # mailbox left behind would pass for a running controller.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    _run(control_head(config.head_controller, config.robot, config.observability, open_rerun))


@app.command
def rerun(*, profile: ProfileDir = _DEFAULT_PROFILE) -> None:
    """Open the recording of the latest session in the rerun viewer."""
    config = RuntimeConfig.load(profile)
    recording = latest_recording(config.observability)
    if recording is None:
        raise SystemExit(f"No session recorded yet in {config.observability.captures_dir}")
    write(f"Opening {recording}\n")
    # The viewer of the rerun installed here, the one that wrote the recording.
    os.execv(sys.executable, [sys.executable, "-m", "rerun", str(recording)])


@app.command
def people(*, profile: ProfileDir = _DEFAULT_PROFILE) -> None:
    """List the user id and name of everyone the robot knows, marking admins and operators.

    With faces kept per session, those the latest session met.
    """
    config = RuntimeConfig.load(profile)
    captures = config.observability.captures_dir.expanduser()
    met = sorted(captures.glob(f"*/{_SESSION_FACES}"), key=lambda faces: faces.stat().st_mtime)
    if isinstance(config.vision.database, SessionFaces) and not met:
        raise SystemExit(f"No session met anyone yet in {captures}")
    database = _face_database(config.vision, met[-1].parent if met else None)
    admins = load_admins(config.admins).user_ids
    granted = database.granted_operators()
    known = database.people()
    if not known:
        write("Nobody is known yet. Name a face with `lune see`, then n.\n")
    for person in known:
        role = (
            "  admin"
            if person.user_id in admins
            else "  operator"
            if person.user_id in granted
            else ""
        )
        write(f"{person.user_id}  {person.name}{role}\n")


async def _see(
    profile_dir: Path,
    viewer: bool,
    video: bool,
    stream: bool,
    window: bool,
    depth: bool,
    *,
    listen: bool,
) -> None:
    config = RuntimeConfig.load(profile_dir)
    await require_servers(*_camera_servers(config), *([_media_server(config)] if stream else []))
    session = start_session(
        config.observability, "sense" if listen else "see", viewer=viewer, console_level="INFO"
    )
    keys = asyncio.Queue[str]()
    if listen and config.active_speaker is None:
        raise SystemExit(f"{profile_dir / 'runtime.yaml'} has no active_speaker to listen with")
    speaker = await _speaker(config.active_speaker) if listen else None
    closed = asyncio.Event()

    def on_key(key: str) -> None:
        if key == "q":
            closed.set()
        else:
            keys.put_nowait(key)

    monitor = _monitor(config, True, window, stream=stream, on_key=on_key)
    recorder = _recorder(session.recorder, None, monitor)
    interaction = Interaction(
        config.interaction,
        None if config.active_speaker is None or not listen else config.active_speaker.delay_s,
        _transforms(config),
        recorder,
    )
    vision = await asyncio.to_thread(
        _face_vision,
        config,
        session.directory,
        recorder,
        video,
        depth=depth,
        speaker=speaker,
        replay=None,
    )
    if stream:
        logger.info("Streaming the window to {}", config.ui.video_page)
    try:
        async with contextlib.AsyncExitStack() as stack:
            group = await stack.enter_async_context(asyncio.TaskGroup())
            tasks = [
                group.create_task(_name_nearest_face(vision, keys)),
                # People engaging and disengaging are logged, and their scores recorded.
                group.create_task(
                    _watch(vision, config.attention, gaze_out(config), interaction, recorder)
                ),
                group.create_task(closed.wait()),
            ]
            if speaker is not None:
                microphone = await stack.enter_async_context(
                    Microphone(config.audio.input_device, speaker.hear)
                )
                # The speaker detector takes the sound in the audio thread; nothing else needs it.
                tasks.append(group.create_task(_drain(microphone.frames())))
                doa = await stack.enter_async_context(_doa(config, recorder, listening=True))
                if doa is not None:
                    tasks.append(group.create_task(interaction.listen(doa.directions())))
            seeing = group.create_task(vision.run())
            # Until the camera fails or the window is closed.
            await asyncio.wait([seeing, tasks[2]], return_when=asyncio.FIRST_COMPLETED)
            for task in [*tasks, seeing]:
                task.cancel()
    finally:
        if monitor is not None:
            monitor.close()


def _monitor(
    config: RuntimeConfig,
    camera: bool,
    window: bool,
    *,
    stream: bool,
    on_key: Callable[[str], None] | None,
) -> CameraMonitor | None:
    """What shows the camera live, if anything does: the window, the stream, or both.

    `on_key` is called in the event loop with each key pressed in the window.
    """
    if not camera or not (window or stream):
        return None
    loop = asyncio.get_running_loop()

    def in_loop(key: str) -> None:
        assert on_key is not None
        loop.call_soon_threadsafe(on_key, key)

    return CameraMonitor(
        window=_WINDOW_SIZE if window else None,
        stream=config.stream if stream else None,
        on_key=None if on_key is None else in_loop,
    )


async def _watch(
    vision: FaceVision,
    config: VisualAttentionConfig,
    gaze: GazeOut | None,
    interaction: Interaction | None,
    recorder: Recorder,
) -> None:
    """Attend to what the camera sees, until cancelled, sending each target to `gaze` if any.

    With an `interaction`, it is shown each frame first, and tells the attention which face
    speaks. Each state is recorded, so whatever shows the camera marks the target.
    """
    async with vision.observations() as observations:
        frames = _with_speaker(observations, interaction)
        async for state in follow(frames, VisualAttention(config), recorder):
            if gaze is not None:
                gaze.send(state)


async def _with_speaker(
    observations: AsyncIterator[VisualObservation], interaction: Interaction | None
) -> AsyncIterator[tuple[VisualObservation, int | None]]:
    """Each observation with the face speaking in it, shown to `interaction` first.

    Nobody speaks without an interaction.
    """
    async for observation in observations:
        if interaction is None:
            yield observation, None
        else:
            interaction.observe(observation)
            yield observation, interaction.speaker()


async def _on_first_frame(vision: FaceVision, then: Callable[[], None]) -> None:
    """Call `then` once the camera's first frame has been seen: models loaded, window shown."""
    async with vision.observations() as observations:
        await anext(aiter(observations))
    then()


async def _speaker(config: ActiveSpeakerConfig | None) -> SpeakerDetector | None:
    return None if config is None else await asyncio.to_thread(open_light_asd, config)


def _doa(
    config: RuntimeConfig, recorder: Recorder, *, listening: bool
) -> AbstractAsyncContextManager[SoundDirections | None]:
    """The profile's microphone array, if it has one and the room is listened to."""
    if config.doa is None or not listening:
        return contextlib.nullcontext(None)
    return open_sound_directions(config.doa, config.robot, recorder)


def _transforms(config: RuntimeConfig) -> StaticTransforms:
    return StaticTransforms(config.transforms)


async def _drain(items: AsyncIterator[object]) -> None:
    async for _ in items:
        pass


async def _name_nearest_face(vision: FaceVision, keys: asyncio.Queue[str]) -> None:
    async with aclosing(read_lines()) as lines:
        while True:
            if await keys.get() != "n":
                continue
            nearest = next((face for face in vision.faces() if face.nearest), None)
            if nearest is None:
                logger.warning("No face is in view to name")
                continue
            write(f"Name of track {nearest.track_id}: ")
            line = await anext(lines, None)
            if line is None:
                return
            if not line.strip():
                continue
            try:
                remembered = await vision.remember(nearest.track_id, line.strip())
            except UnknownTrackError:
                logger.warning("Track {} left before it was named", nearest.track_id)
                continue
            if remembered.previous is not None:
                logger.info(
                    "Track {} was recognized as {}", nearest.track_id, remembered.previous.name
                )
            write(f"{remembered.person.name} is user {remembered.person.user_id}\n")


def _face_vision(
    config: RuntimeConfig,
    session: Path,
    recorder: Recorder,
    record_video: bool,
    *,
    depth: bool,
    speaker: SpeakerDetector | None,
    replay: tuple[Path, threading.Event] | None,
) -> FaceVision:
    """The camera pipeline.

    With `replay`, it watches that video file in place of the camera, and sets the event as the
    file starts.
    """
    vision = config.vision
    return FaceVision(
        vision if depth else vision.model_copy(update={"depth": None}),
        _face_database(vision, session),
        recorder=recorder,
        record_video=record_video,
        speaker=speaker,
        open_camera=_camera_opener(config, replay),
        camera_poses=None if replay is not None else _camera_poses(config),
    )


def _camera_poses(config: RuntimeConfig) -> CameraPoses | None:
    """Where the head camera is, from the head controller, for a robot's camera that it turns."""
    if not isinstance(config.vision.camera.source, RobotSource) or config.head_controller is None:
        return None
    robot = config.robot
    assert robot is not None, "validated with the runtime config"
    return PublishedCameraPoses(CameraPoseReader(robot.namespace, "lune_vision_poses"))


def _camera_opener(
    config: RuntimeConfig, replay: tuple[Path, threading.Event] | None
) -> Callable[[], FrameSource]:
    camera = config.vision.camera
    if replay is not None:
        return lambda: VideoFile(replay[0], camera, replay[1])
    match camera.source:
        case V4l2Source() as source:
            return lambda: Camera(source, camera.width, camera.height)
        case RobotSource():
            robot = config.robot
            assert robot is not None, "validated with the runtime config"
            return lambda: RobotCamera(robot, "lune_vision", (camera.width, camera.height))
        case _:
            assert_never(camera.source)


def _captioned(user_input: UserInput, vision: FaceVision | None) -> UserInput:
    """`user_input`, showing each sentence over the camera image too."""
    if vision is None:
        return user_input
    return _CaptionedInput(user_input, vision)


class _CaptionedInput:
    def __init__(self, user_input: UserInput, vision: FaceVision) -> None:
        self._user_input = user_input
        self._vision = vision

    async def utterances(self) -> AsyncGenerator[UserUtterance]:
        async for utterance in self._user_input.utterances():
            match utterance.speaker:
                case None:
                    # Not attributed: taken to be the face in front, as the agent does.
                    nearest = next((face for face in self._vision.faces() if face.nearest), None)
                    if nearest is not None:
                        self._vision.caption(nearest.track_id, utterance.text)
                case SeenSpeaking(track_id=track_id):
                    self._vision.caption(track_id, utterance.text)
                case NobodySeenSpeaking():
                    pass
                case _:
                    assert_never(utterance.speaker)
            yield utterance


def _face_database(config: FaceVisionConfig, session: Path | None) -> FaceDatabase:
    """Known people: those of every session, or of `session` alone, a session's directory.

    Raises:
        ValueError: If faces are kept per session, without one.
    """
    match config.database:
        case KeptFaces(path=path):
            file = path.expanduser()
        case SessionFaces():
            if session is None:
                raise ValueError("Faces are kept per session, and there is none")
            file = session / _SESSION_FACES
        case _:
            assert_never(config.database)
    return FaceDatabase(file, config.max_embeddings_per_person)


async def _with_vision(
    main: Coroutine[None, None, None],
    vision: FaceVision | None,
    monitor: CameraMonitor | None,
    attention: VisualAttentionConfig,
    gaze: GazeOut | None,
    interaction: Interaction | None,
    doa: SoundDirections | None,
    recorder: Recorder,
    on_ready: Callable[[], None] | None,
) -> None:
    """Run `main` while the camera is watched, shown and attended to.

    With `gaze`, the head looks at the attention's target; with an `interaction`, it is shown what
    the camera sees meanwhile, and told where `doa` hears speech from. `on_ready` is called
    once all of it runs: once the first frame is seen, or at once without a camera.

    A camera failure stops `main`; closing the window only closes it.
    """
    if vision is None:
        if on_ready is not None:
            on_ready()
        await main
        return
    try:
        async with asyncio.TaskGroup() as group:
            if on_ready is not None:
                group.create_task(_on_first_frame(vision, on_ready))
            seeing = group.create_task(vision.run())
            watching = [group.create_task(_watch(vision, attention, gaze, interaction, recorder))]
            if interaction is not None and doa is not None:
                watching.append(group.create_task(interaction.listen(doa.directions())))
            await main
            seeing.cancel()
            for task in watching:
                task.cancel()
    finally:
        if monitor is not None:
            monitor.close()


async def _chat_with_llm(profile_dir: Path, system_prompt: bool) -> None:
    config = RuntimeConfig.load(profile_dir)
    await require_servers(_llm_server(config))
    model = OpenAiLanguageModel(config.llm)
    tools = TaskTools.specs if system_prompt else ()
    messages: list[Message] = []
    if system_prompt:
        messages.append(
            SystemMessage(content=render_system_prompt(Profile.load(profile_dir), vision=False))
        )
    async for line in read_lines():
        messages.append(UserMessage(content=line.strip()))
        text: list[str] = []
        calls: list[ToolCall] = []
        async for output in model.stream(messages, tools):
            match output:
                case TextDelta():
                    write(output.text)
                    text.append(output.text)
                case TextEnd():
                    pass
                case ToolCall():
                    write(f"\n[tool call] {output.name}({output.arguments})")
                    calls.append(output)
                case _:
                    assert_never(output)
        write("\n")
        messages.append(AssistantMessage(content="".join(text), tool_calls=tuple(calls)))
        messages.extend(
            ToolResultMessage(tool_call_id=call.id, content='{"status": "not run in lune llm"}')
            for call in calls
        )
