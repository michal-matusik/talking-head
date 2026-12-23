"""TalkingFace against a fake render server and a fake audio clock (no GPU, sound card or window)."""
import json
import socket
import struct
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from talking_head import face as face_module
from talking_head.face import FPS, SAMPLERATE, AudioClock, TalkingFace

CYCLE = 100


class FakeClock:
    def __init__(self):
        self.now = -1.0
        self.played = []

    def play(self, audio):
        self.played.append(audio)
        self.now = 0.0

    def position(self):
        return self.now

    def stop(self):
        pass

    def close(self):
        pass


@pytest.fixture
def server():
    """Speaks the render server's protocol; frames are labelled instead of being real JPEGs."""
    listener = socket.create_server(("127.0.0.1", 0))
    renders = []

    def serve():
        conn, _ = listener.accept()
        with conn:
            for line in conn.makefile("rb"):
                req = json.loads(line)
                if req["cmd"] == "info":
                    header, frames = {"avatar": "me", "frames": CYCLE, "fps": FPS, "width": 4, "height": 4}, []
                elif req["cmd"] == "idle":
                    frames = [f"idle{i}".encode() for i in range(CYCLE)]
                    header = {"frames": CYCLE}
                else:
                    renders.append(req)
                    n = int(sf.info(req["wav"]).duration * FPS)
                    frames = [f"talk{i}".encode() for i in range(n)]
                    header = {"frames": n}
                conn.sendall((json.dumps(header) + "\n").encode())
                for frame in frames:
                    conn.sendall(struct.pack(">I", len(frame)) + frame)

    threading.Thread(target=serve, daemon=True).start()
    yield SimpleNamespace(port=listener.getsockname()[1], renders=renders)
    listener.close()


@pytest.fixture
def face(server, tmp_path, monkeypatch):
    monkeypatch.setattr(face_module, "AudioClock", FakeClock)
    face = TalkingFace(avatar="me", port=server.port, work_dir=tmp_path)
    face.start()
    yield face
    face.close()


def seconds(n):
    return np.zeros(int(SAMPLERATE * n), dtype=np.float32)


def test_idle_loop_plays_and_wraps(face):
    frames = [face._next_frame() for _ in range(CYCLE + 1)]
    assert frames[0] == frames[-1] == b"idle0"
    assert frames[-2] == b"idle99"


def test_picture_follows_the_audio_clock_then_idle_resumes_after_speech(face, server):
    face.speak(seconds(1))
    start = server.renders[0]["start_frame"]
    assert face._next_frame() == b"talk0"
    face._clock.now = 0.5
    assert face._next_frame() == b"talk12"
    face._clock.now = 1.01
    assert face._next_frame() == f"idle{(start + FPS) % CYCLE}".encode()
    face.wait_until_idle()


def test_queued_speech_continues_from_the_previous_utterance(face, server):
    face.speak(seconds(1))
    face.speak(seconds(1))
    first, second = (r["start_frame"] for r in server.renders)
    assert second == (first + FPS) % CYCLE


def test_holds_the_last_frame_when_rendering_falls_behind(face):
    face.speak(seconds(1))
    face._next_frame()
    face._current.done = False
    face._current.frames = face._current.frames[:10]
    face._clock.now = 0.8
    assert face._next_frame() == b"talk9"


def test_rejects_wrong_sample_rate(face):
    with pytest.raises(ValueError, match="24000 Hz"):
        face.speak(seconds(1), samplerate=16000)


def test_explains_when_another_avatar_is_running(server, tmp_path):
    face = TalkingFace(avatar="anna", port=server.port, work_dir=tmp_path)
    with pytest.raises(RuntimeError, match="'me' is already running"):
        face.start()
    face.close()


def test_audio_clock_accounts_for_output_latency(monkeypatch):
    stream = SimpleNamespace(time=10.0, start=lambda: None)
    monkeypatch.setattr(face_module.sd, "OutputStream", lambda **kwargs: stream)
    clock = AudioClock()
    clock.play(np.ones(SAMPLERATE, dtype=np.float32))
    assert clock.position() < 0  # nothing handed to the sound card yet
    out = np.zeros((480, 1), dtype=np.float32)
    clock._callback(out, 480, SimpleNamespace(outputBufferDacTime=10.1), None)
    assert out.all()
    assert clock.position() == pytest.approx(-0.1)  # buffered, but not audible yet
    stream.time = 10.35
    assert clock.position() == pytest.approx(0.25)
