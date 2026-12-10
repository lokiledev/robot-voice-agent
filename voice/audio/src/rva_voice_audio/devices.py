import asyncio
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable
from types import TracebackType
from typing import Final, Self

import numpy as np
import numpy.typing as npt
import sounddevice
from loguru import logger

from rva_schemas.audio import AudioClip
from rva_voice_audio.vad import FRAME_SAMPLES, SAMPLE_RATE


class Microphone:
    """Mono 16 kHz capture in 512-sample frames, the unit Silero VAD scores."""

    def __init__(
        self,
        device: str | None,
        on_frame: Callable[[float, npt.NDArray[np.float32]], None] | None,
    ) -> None:
        """Open the device; capture starts on entering.

        Args:
            device: The input device's name, or `None` for the system's default.
            on_frame: Also called with each frame and when it was heard, from `time.monotonic`,
                in the audio thread as soon as the frame is captured: the frames' queue would
                delay it.
        """
        self._on_frame: Final = on_frame
        self._frames: Final = asyncio.Queue[npt.NDArray[np.float32]]()
        self._loop: Final = asyncio.get_running_loop()
        self._stream: Final = sounddevice.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            channels=1,
            dtype="float32",
            device=device,
            callback=self._on_audio,
        )

    async def __aenter__(self) -> Self:
        self._stream.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stream.stop()
        self._stream.close()

    async def frames(self) -> AsyncGenerator[npt.NDArray[np.float32]]:
        while True:
            yield await self._frames.get()

    def _on_audio(
        self,
        indata: npt.NDArray[np.float32],
        frames: int,
        stream_time: object,
        status: sounddevice.CallbackFlags,
    ) -> None:
        if status:
            logger.warning("Microphone: {}", status)
        frame = indata[:, 0].copy()
        if self._on_frame is not None:
            self._on_frame(time.monotonic(), frame)
        self._loop.call_soon_threadsafe(self._frames.put_nowait, frame)


class ClipQueue:
    """Clips waiting to be played, read back to back with no gap between them."""

    def __init__(self) -> None:
        self._clips: Final = deque[npt.NDArray[np.float32]]()
        # Into the first clip.
        self._position = 0

    @property
    def empty(self) -> bool:
        return not self._clips

    def add(self, samples: npt.NDArray[np.float32]) -> None:
        self._clips.append(samples)

    def clear(self) -> None:
        self._clips.clear()
        self._position = 0

    def read(self, out: npt.NDArray[np.float32]) -> int:
        """Fill `out` with the next samples, the next clip's right after the last's, then silence.

        Returns:
            How many samples were read, before the silence.
        """
        read = 0
        while read < len(out) and self._clips:
            clip = self._clips[0]
            chunk = clip[self._position : self._position + len(out) - read]
            out[read : read + len(chunk)] = chunk
            read += len(chunk)
            self._position += len(chunk)
            if self._position == len(clip):
                self._clips.popleft()
                self._position = 0
        out[read:] = 0
        return read


class Speaker:
    """Plays the clips it is given back to back, and can be cut off at any moment."""

    def __init__(self, device: str | None, sample_rate: int) -> None:
        self._sample_rate: Final = sample_rate
        self._loop: Final = asyncio.get_running_loop()
        self._lock: Final = threading.Lock()
        self._queue: Final = ClipQueue()
        # Since `drain` last returned.
        self._played = 0
        self._drained: asyncio.Future[int] | None = None
        self._interrupted = False
        self._stream: Final = sounddevice.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
            callback=self._on_output,
        )

    async def __aenter__(self) -> Self:
        self._stream.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stream.stop()
        self._stream.close()

    @property
    def interrupted(self) -> bool:
        """Whether it was cut off since the last `reset`."""
        return self._interrupted

    def reset(self) -> None:
        """Allow playing again after an interruption."""
        with self._lock:
            self._interrupted = False
            self._played = 0

    def interrupt(self) -> None:
        """Stop what is playing now and refuse new clips until `reset`."""
        with self._lock:
            self._interrupted = True
            self._queue.clear()
            drained, self._drained = self._drained, None
            if drained is None:
                # For the next `drain` to return.
                return
            played, self._played = self._played, 0
        if not drained.done():
            drained.set_result(played)

    def queue(self, clip: AudioClip) -> None:
        """Play `clip` after those queued: right after the last, if it has not ended yet.

        Refused once interrupted, until `reset`.

        Raises:
            ValueError: If the clip's sample rate is not the speaker's.
        """
        if clip.sample_rate != self._sample_rate:
            raise ValueError(f"Speaker plays {self._sample_rate} Hz, got {clip.sample_rate} Hz")
        with self._lock:
            if not self._interrupted:
                self._queue.add(clip.samples)

    async def drain(self) -> int:
        """Wait until the clips queued have played, or it is cut off.

        Returns:
            How many samples were played since `drain` last returned: all those queued, unless
            it was interrupted.
        """
        with self._lock:
            if self._queue.empty:
                played, self._played = self._played, 0
                return played
            drained = self._drained = asyncio.Future[int](loop=self._loop)
        return await drained

    def _on_output(
        self,
        outdata: npt.NDArray[np.float32],
        frames: int,
        time: object,
        status: sounddevice.CallbackFlags,
    ) -> None:
        with self._lock:
            self._played += self._queue.read(outdata[:, 0])
            if not self._queue.empty or self._drained is None:
                return
            drained, self._drained = self._drained, None
            played, self._played = self._played, 0
        self._loop.call_soon_threadsafe(_finish, drained, played)


def _finish(done: asyncio.Future[int], played: int) -> None:
    if not done.done():
        done.set_result(played)
