"""The face: shows the avatar in a window and lip-syncs speech through the MuseTalk render server.

The render server (MuseTalk repo, scripts/render_server.py) keeps the models loaded and turns
audio into video frames. This module:
  - starts the server if it isn't running, and connects to it
  - plays the "idle" loop (avatar with a closed mouth) whenever nothing is being said
  - for each piece of speech: asks the server to render it, buffers a few frames, then plays
    the audio and shows frame k at time k/25 s after the audio started (the audio is the clock)

macOS only lets the main thread draw windows, so run_window() must be called from the main
thread; speak() and wait_until_idle() are called from the conversation thread.
"""
import collections
import json
import os
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd
import soundfile as sf

FPS = 25
PREBUFFER_FRAMES = 8          # frames to have ready before starting the audio (one render batch)
START_LEAD_FRAMES = 25        # guess of how far the idle loop moves before new speech starts playing
MUSETALK_DIR = Path(os.environ.get("MUSETALK_DIR", Path.home() / "github" / "MuseTalk"))


class Utterance:
    def __init__(self, audio, samplerate, start_frame, n_frames):
        self.audio = audio
        self.samplerate = samplerate
        self.start_frame = start_frame
        self.n_frames = n_frames      # updated to the server's exact count once it answers
        self.frames = []              # JPEG bytes, appended by the conversation thread
        self.done = False             # all frames received
        self.t0 = None                # when the audio started playing


class TalkingFace:
    def __init__(self, avatar="sun", host="127.0.0.1", port=8765, work_dir="outputs/face", title="talking head"):
        self.avatar, self.host, self.port, self.title = avatar, host, port, title
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._server_proc = None
        self._sock = None
        self._reader = None
        self._lock = threading.Lock()
        self._queue = collections.deque()  # utterances waiting to play
        self._current = None               # utterance playing now
        self._pos = 0                      # current frame in the avatar's cycle
        self._next_free = None             # first cycle frame after everything queued
        self._counter = 0
        self.running = True

    # ---------- connection to the render server ----------

    def start(self, timeout=180):
        """Connect to the render server (starting it if needed) and load the idle loop."""
        if not self._try_connect():
            self._launch_server()
            deadline = time.time() + timeout
            while not self._try_connect():
                if self._server_proc.poll() is not None:
                    raise RuntimeError(f"render server exited; see {self.work_dir / 'render_server.log'}")
                if time.time() > deadline:
                    raise TimeoutError("render server did not start in time")
                time.sleep(1)
        info = self._request({"cmd": "info"})
        self.cycle, self.width, self.height = info["frames"], info["width"], info["height"]
        header = self._request({"cmd": "idle"})
        self.idle = [self._read_frame() for _ in range(header["frames"])]
        print(f"face ready: {self.width}x{self.height}, {self.cycle}-frame cycle")

    def _try_connect(self):
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=2)
            self._sock.settimeout(None)
            self._reader = self._sock.makefile("rb")
            return True
        except OSError:
            return False

    def _launch_server(self):
        print("starting render server (loading models, ~30-60 s)...")
        python = MUSETALK_DIR / ".venv-fp16" / "bin" / "python"
        log = open(self.work_dir / "render_server.log", "w")
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
        self._server_proc = subprocess.Popen(
            [str(python), "-m", "scripts.render_server", "--avatar", self.avatar,
             "--port", str(self.port), "--use_float16", "--taesd"],
            cwd=MUSETALK_DIR, stdout=log, stderr=subprocess.STDOUT, env=env,
        )

    def _request(self, obj):
        self._sock.sendall((json.dumps(obj) + "\n").encode())
        return json.loads(self._reader.readline())

    def _read_frame(self):
        (length,) = struct.unpack(">I", self._reader.read(4))
        return self._reader.read(length)

    # ---------- called from the conversation thread ----------

    def speak(self, audio, samplerate=24000):
        """Render and queue one piece of speech. Returns once all its frames have arrived
        (faster than real time), so the next piece can be rendered while this one plays."""
        audio = np.asarray(audio, dtype=np.float32)
        n_est = int(len(audio) / samplerate * FPS)
        with self._lock:
            busy = self._current is not None or self._queue
            start = self._next_free if busy else self._pos + START_LEAD_FRAMES
            start %= self.cycle
            utt = Utterance(audio, samplerate, start, n_est)
            self._next_free = start + n_est
            self._queue.append(utt)

        self._counter += 1
        wav = (self.work_dir / f"speech_{self._counter % 20}.wav").resolve()
        sf.write(wav, audio, samplerate)
        header = self._request({"cmd": "render", "wav": str(wav), "start_frame": start})
        utt.n_frames = header["frames"]
        for _ in range(utt.n_frames):
            utt.frames.append(self._read_frame())
        utt.done = True

    def wait_until_idle(self):
        """Block until everything queued has been played (call before listening again)."""
        while self.running:
            with self._lock:
                if self._current is None and not self._queue:
                    return
            time.sleep(0.05)

    # ---------- main thread: the window ----------

    def run_window(self):
        """Draw the face at 25 fps until the window is closed or close() is called."""
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, self.width, self.height)
        tick = 1.0 / FPS
        next_tick = time.perf_counter()
        shown = None
        while self.running:
            now = time.perf_counter()
            jpg = self._frame_for(now)
            if jpg is not shown:
                cv2.imshow(self.title, cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
                shown = jpg
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                self.running = False
                break
            next_tick += tick
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()  # fell behind: don't try to catch up
        cv2.destroyAllWindows()

    def _frame_for(self, now):
        with self._lock:
            # start the next utterance once enough frames are buffered
            if self._current is None and self._queue:
                nxt = self._queue[0]
                if nxt.done or len(nxt.frames) >= PREBUFFER_FRAMES:
                    self._queue.popleft()
                    self._current = nxt
                    nxt.t0 = now
                    self._pos = nxt.start_frame
                    sd.play(nxt.audio, nxt.samplerate)

            utt = self._current
            if utt is not None:
                k = int((now - utt.t0) * FPS)
                if utt.done and k >= utt.n_frames:
                    # finished: continue the idle loop right after the last spoken frame
                    self._pos = (utt.start_frame + utt.n_frames) % self.cycle
                    self._current = None
                    if not self._queue:
                        self._next_free = None
                elif k < len(utt.frames):
                    return utt.frames[k]
                elif utt.frames:
                    return utt.frames[-1]  # renderer fell behind: hold the last frame

            jpg = self.idle[self._pos % self.cycle]
            self._pos = (self._pos + 1) % self.cycle
            return jpg

    def close(self):
        """Stop everything. Safe to call more than once and from any thread."""
        with self._lock:
            if getattr(self, "_closed", False):
                return
            self._closed = True
            self.running = False
            playing = self._current is not None
        if playing:
            sd.stop()  # stopping audio that isn't playing makes macOS print an AUHAL -50 error
        if self._sock:
            self._sock.close()
        if self._server_proc:
            self._server_proc.terminate()
