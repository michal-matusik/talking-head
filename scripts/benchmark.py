"""Measure the numbers quoted in the README: render FPS, speedup, latency and lip-sync error.

Run with:  uv run scripts/benchmark.py --avatar me        (under two minutes; opens the face window)

Uses the real models, window and sound card clock. The microphone is never opened: the
questions are synthesised with Kokoro. The replies are played as silence.
"""
import argparse
import platform
import statistics
import subprocess
import threading
import time
from pathlib import Path

import cv2
import mlx_whisper
import numpy as np

from talking_head import app
from talking_head.face import FPS, SAMPLERATE, TalkingFace

WHISPER_MODELS = ["mlx-community/whisper-base.en-mlx", "mlx-community/whisper-small.en-mlx",
                  "mlx-community/whisper-large-v3-turbo"]
QUESTIONS = ["Why do we see faces in clouds?", "What makes a good question?", "Why is the sky blue at noon?"]
CLIP_TEXT = "I was wondering why the sky looks blue during the day, but turns orange and red in the evening."
RUNS = 5


class ProbedFace(TalkingFace):
    """TalkingFace that is muted and records when audio starts and which frame is shown when."""

    def start(self):
        super().start()
        self.audible_at = None   # when the first sample since reset() reached the speaker
        self.lags = []           # seconds the heard audio is ahead of the start of the frame on screen
        self.held = 0            # refreshes where the frame wanted had not been rendered yet
        self._shown = None
        play = self._clock.play
        self._clock.play = lambda audio: play(np.zeros_like(audio))
        wait_key = cv2.waitKey

        def probed_wait_key(delay):   # run_window() calls this right after drawing the frame
            key = wait_key(delay)
            self._probe()
            return key

        cv2.waitKey = probed_wait_key

    def _next_frame(self):
        jpg = super()._next_frame()
        utt = self._current
        self._shown = None
        if utt is not None:
            k = next((i for i, frame in enumerate(utt.frames) if frame is jpg), None)
            self._shown = None if k is None else (utt, k)
        return jpg

    def _probe(self):
        heard = self._clock.position()
        if self._shown is None or heard < 0:
            return
        utt, k = self._shown
        if self.audible_at is None:
            self.audible_at = time.perf_counter() - heard
        self.lags.append(heard - k / FPS)
        if not utt.done and k == len(utt.frames) - 1 and heard * FPS >= k + 2:
            self.held += 1


def median_ms(run, n=RUNS):
    run()  # warm up
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        run()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def synthesise(companion, text):
    return np.concatenate([np.asarray(a) for _, _, a in companion.tts(text, voice="af_heart")])


def to_mic_rate(audio):
    step = SAMPLERATE / app.MIC_RATE
    return np.interp(np.arange(0, len(audio), step), np.arange(len(audio)), audio).astype(np.float32)


def measure(face, companion, rows):
    clip = synthesise(companion, CLIP_TEXT)
    mic_clip = to_mic_rate(clip)
    seconds = len(clip) / SAMPLERATE

    # rendering, one utterance at a time, while the window keeps playing
    fps = []
    for i in range(RUNS + 1):
        t0 = time.perf_counter()
        face.speak(clip)
        if i:  # the first run is a warm-up
            fps.append(int(seconds * FPS) / (time.perf_counter() - t0))
    with face._lock:  # skip the playback of what was just rendered
        face._queue.clear()
        face._current = face._next_free = None
    rate = statistics.median(fps)
    rows.append((f"Render speed ({face.width}x{face.height}, {seconds:.1f} s of speech)", f"{rate:.0f} FPS"))
    rows.append((f"Speedup over {FPS} FPS playback", f"{rate / FPS:.2f}x"))

    # whole turns, as in Companion.run() but starting from a finished recording
    face.lags, face.held = [], 0
    latencies = []
    for question in QUESTIONS:
        recording = to_mic_rate(synthesise(companion, question))
        companion.messages = companion.messages[:1]
        face.audible_at = None
        t0 = time.perf_counter()
        companion.speak(companion.reply(companion.transcribe(recording)))
        latencies.append(face.audible_at - t0)
    rows.append((f"Recording finished to first audible speech, median of {len(QUESTIONS)}",
                 f"{statistics.median(latencies):.2f} s (range {min(latencies):.2f}-{max(latencies):.2f})"))
    lags = np.array(face.lags) * 1000
    frame_ms = 1000 / FPS
    rows.append((f"Lip-sync error, audio clock against the middle of the frame shown, median (n={len(lags)})",
                 f"{np.median(np.abs(lags - frame_ms / 2)):.0f} ms"))
    rows.append(("Lip-sync error, 95th percentile", f"{np.percentile(np.abs(lags - frame_ms / 2), 95):.0f} ms"))
    rows.append(("Refreshes that had to hold a frame because rendering was behind", f"{face.held} of {len(lags)}"))

    # speech-to-text
    for model in WHISPER_MODELS:
        ms = median_ms(lambda m=model: mlx_whisper.transcribe(mic_clip, path_or_hf_repo=m, language="en"))
        rows.append((f"Transcribe a {seconds:.1f} s clip, {model.split('/')[1]}", f"{ms:.0f} ms"))
    detect = median_ms(lambda: mlx_whisper.transcribe(mic_clip, path_or_hf_repo=WHISPER_MODELS[-1]))
    rows.append(("Extra for language detection, whisper-large-v3-turbo", f"{detect - ms:.0f} ms"))


def main():
    parser = argparse.ArgumentParser(description="Measure render FPS, latency and lip-sync error.")
    parser.add_argument("--avatar", default="me")
    parser.add_argument("--llm", default="qwen3:14b")
    args = parser.parse_args()

    face = ProbedFace(avatar=args.avatar, work_dir=Path("outputs") / "benchmark")
    rows, errors = [], []
    try:
        face.start()
        companion = app.Companion(face, args.llm, voice="am_adam")
        companion.warm_up()

        def work():
            try:
                measure(face, companion, rows)
            except Exception as error:  # noqa: BLE001 - raised again on the main thread
                errors.append(error)
            finally:
                face.close()

        threading.Thread(target=work, daemon=True).start()
        face.run_window()
    finally:
        face.close()
    if errors:
        raise errors[0]

    def sysctl(name):
        return subprocess.check_output(["sysctl", "-n", name], text=True).strip()

    memory = int(sysctl("hw.memsize")) // 2**30
    print(f"\n{sysctl('machdep.cpu.brand_string')}, {memory} GB, macOS {platform.mac_ver()[0]}, {args.llm}\n")
    print("| Measurement | Result |\n| --- | --- |")
    for name, value in rows:
        print(f"| {name} | {value} |")


if __name__ == "__main__":
    main()
