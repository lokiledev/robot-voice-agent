import numpy as np

from rva_voice_audio.devices import ClipQueue


def test_clips_are_read_back_to_back_then_silence() -> None:
    queue = ClipQueue()
    queue.add(np.array([1, 2, 3], np.float32))
    queue.add(np.array([4, 5], np.float32))
    first, second = np.full(4, 9, np.float32), np.full(4, 9, np.float32)

    assert queue.read(first) == 4
    assert queue.read(second) == 1
    assert first.tolist() == [1, 2, 3, 4]
    assert second.tolist() == [5, 0, 0, 0]
    assert queue.empty


def test_a_cleared_queue_reads_silence() -> None:
    queue = ClipQueue()
    queue.add(np.array([1, 2, 3], np.float32))
    out = np.full(2, 9, np.float32)
    queue.read(out)
    queue.clear()
    queue.add(np.array([7], np.float32))

    assert queue.read(out) == 1
    assert out.tolist() == [7, 0]
