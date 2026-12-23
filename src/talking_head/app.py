"""The conversation loop: microphone -> VAD -> Whisper -> Ollama -> Kokoro -> lip-synced face.

Run with:  uv run talking-head --avatar me
"""
import argparse
import collections
import os
import threading
import time
from pathlib import Path

import mlx_whisper
import numpy as np
import ollama
import sounddevice as sd
from kokoro import KPipeline
from silero_vad import VADIterator, load_silero_vad

from talking_head.face import TalkingFace
from talking_head.text import is_finish_phrase, split_sentences

SYSTEM_PROMPT = (
    "You are a friendly companion. Help the user explore interesting ideas and think logically "
    "and step by step. Answer in 1-4 sentences max - like you are speaking face to face. "
    "Do not return emojis."
)

# Speech-to-text model. On a 5.8 s clip (M3 Max, scripts/benchmark.py): large-v3-turbo 275 ms,
# small.en 111 ms, base.en 48 ms. If it mishears you, switch back, e.g.:
#   WHISPER_MODEL=mlx-community/whisper-large-v3-turbo uv run talking-head
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "mlx-community/whisper-base.en-mlx")
WHISPER_LANGUAGE = "en"  # fixing the language skips Whisper's detection pass (230 ms on large-v3-turbo)

MIC_RATE = 16000
MIC_BLOCK = 512               # samples per read; the block size Silero VAD expects at 16 kHz
PRE_ROLL_BLOCKS = 16          # audio kept from before speech is detected (~0.5 s)


class Companion:
    """Holds the loaded models and the chat history, and runs conversation turns."""

    def __init__(self, face, llm_model, voice):
        self.face = face
        self.llm_model = llm_model
        self.voice = voice
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.vad_model = load_silero_vad()
        self.tts = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

    def warm_up(self):
        """Load every model once so the first real turn isn't slowed by loading."""
        t0 = time.perf_counter()
        self._whisper(np.zeros(MIC_RATE, dtype=np.float32))
        t1 = time.perf_counter()
        ollama.chat(model=self.llm_model, messages=[{"role": "user", "content": "hi"}],
                    think=False, keep_alive=-1, options={"num_predict": 1})
        t2 = time.perf_counter()
        list(self.tts("Hi.", voice=self.voice))
        t3 = time.perf_counter()
        print(f"warm-up: whisper {t1 - t0:.2f}s, llm {t2 - t1:.2f}s, tts {t3 - t2:.2f}s")

    def _whisper(self, audio):
        return mlx_whisper.transcribe(audio, path_or_hf_repo=WHISPER_MODEL, language=WHISPER_LANGUAGE)

    def record(self):
        """Record from the microphone until the user has said something and stopped talking."""
        vad = VADIterator(self.vad_model, sampling_rate=MIC_RATE, threshold=0.5, min_silence_duration_ms=500)
        pre_roll = collections.deque(maxlen=PRE_ROLL_BLOCKS)  # silence before speech is dropped
        speech = []
        with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="float32", blocksize=MIC_BLOCK) as stream:
            print("listening...")
            while True:
                block = stream.read(MIC_BLOCK)[0].flatten()
                (speech if speech else pre_roll).append(block)
                event = vad(block) or {}
                if "start" in event:
                    speech = list(pre_roll)
                elif "end" in event and speech:
                    return np.concatenate(speech)

    def transcribe(self, audio):
        t0 = time.perf_counter()
        text = self._whisper(audio)["text"].strip()
        print(f"you: {text}  [transcribed in {time.perf_counter() - t0:.2f}s]")
        return text

    def reply(self, text):
        """Yield the reply sentence by sentence while Ollama is still generating it."""
        self.messages.append({"role": "user", "content": text})
        full = []

        def tokens():
            for chunk in ollama.chat(model=self.llm_model, messages=self.messages,
                                     think=False, stream=True, keep_alive=-1):
                token = chunk.message.content or ""
                print(token, end="", flush=True)
                full.append(token)
                yield token
            print()

        yield from split_sentences(tokens())
        self.messages.append({"role": "assistant", "content": "".join(full)})

    def speak(self, sentences):
        """Synthesise each sentence as it arrives and hand it to the face, which plays it.

        face.speak() returns once a piece is rendered (faster than real time), so the next
        sentence is synthesised and rendered while the previous one is still playing.
        """
        t0 = time.perf_counter()
        first = True
        for sentence in sentences:
            for _, _, audio in self.tts(sentence, voice=self.voice):
                if first:
                    print(f"[first audio {time.perf_counter() - t0:.2f}s] ", end="")
                    first = False
                self.face.speak(audio)
        self.face.wait_until_idle()  # don't start listening while the face is still talking

    def run(self):
        """Take turns until the user says a finish phrase or closes the window."""
        try:
            while self.face.running:
                text = self.transcribe(self.record())
                if not text.strip(". "):
                    continue
                if is_finish_phrase(text):
                    break
                self.speak(self.reply(text))
        except Exception:
            if self.face.running:  # otherwise the window was closed mid-reply, which is fine
                raise
        finally:
            self.face.close()  # closes the window, which ends the main thread


def main():
    parser = argparse.ArgumentParser(description="Talk to a local AI companion with a lip-synced face.")
    parser.add_argument("--avatar", default="me", help="avatar made with scripts/prepare_avatar.sh (default: me)")
    parser.add_argument("--llm", default="qwen3:14b", help="Ollama model (default: qwen3:14b)")
    parser.add_argument("--voice", default="am_adam", help="Kokoro voice (default: am_adam)")
    args = parser.parse_args()

    face = TalkingFace(avatar=args.avatar, work_dir=Path("outputs") / "face")
    try:
        face.start()
        companion = Companion(face, args.llm, args.voice)
        companion.warm_up()
        # macOS only lets the main thread draw windows, so the conversation runs in the background
        threading.Thread(target=companion.run, daemon=True).start()
        face.run_window()
    except KeyboardInterrupt:
        pass
    finally:
        face.close()


if __name__ == "__main__":
    main()
