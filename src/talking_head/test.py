"""
Records 5-second audio from devices microphone, transcribes it with whisper, prints text to cli, generates response with qwen3:14b on ollama, speaks the text back to user with kokoro
"""
import sounddevice as sd
from kokoro import KPipeline
import mlx_whisper
import soundfile as sf
from pathlib import Path
import ollama
import os
import time
from silero_vad import load_silero_vad, VADIterator
import numpy as np
import queue
import threading
import re

try:
	from face import TalkingFace  # run as a script: uv run src/talking_head/test.py
except ImportError:
	from talking_head.face import TalkingFace

messages = [
	{"role": "system", 
	"content": "You are a friendly companion. Help the user explore interesting ideas and think logically and step by step. Answer in 1-4 sentences max - like you are speaking face to face. Do not return emojis."
	}
]

start_time = time.perf_counter()

pipeline = KPipeline(lang_code="a")

BASE = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

FINISH_PHRASES = {"finish", "the end"}

# Speech-to-text model. On ~5 s clips (M3 Pro): large-v3-turbo ~265 ms, small.en ~100 ms,
# base.en ~40 ms. If it mishears you, switch back, e.g.:
#   WHISPER_MODEL=mlx-community/whisper-large-v3-turbo uv run src/talking_head/test.py
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "mlx-community/whisper-base.en-mlx")
WHISPER_LANGUAGE = "en"  # fixing the language skips Whisper's detection pass (~200 ms on large models)
LLM_MODEL = "qwen3:14b"

silero_model = load_silero_vad()

def record_audio():
	chunks = [] 
	vad = VADIterator(silero_model, sampling_rate=16000, threshold=0.5, min_silence_duration_ms=500)

	with sd.InputStream(
		samplerate=16000, channels=1, dtype="float32", blocksize=512) as stream:
		print("listening...")
		started = False
		while True:	
			audio, overflow = stream.read(512)
			chunks.append(audio.flatten())
			event = vad(audio.flatten(), return_seconds=True)
			if event is None:
				continue
			if "start" in event:
				started = True
			if "end" in event and started:
				print("finished talking")
				break				
	return np.concatenate(chunks)

def transcribe_audio(audio):
	t0 = time.perf_counter()
	result = mlx_whisper.transcribe(audio, path_or_hf_repo=WHISPER_MODEL, language=WHISPER_LANGUAGE)
	t1 = time.perf_counter()
	result['text'] = result["text"].strip()

	print(result["text"])
	print(result["language"])
	print(f"time to transcribe {(t1 - t0):.2f}")
	return result


SENTENCE_END = re.compile(r'[.!?…]+["\')\]]?\s')

def stream_response(text):
	"""Yields complete sentences as Ollama generates them."""
	messages.append({"role": "user", "content": text})
	t0 = time.perf_counter()
	buf, full, first = "", "", True

	for chunk in ollama.chat(model=LLM_MODEL, messages=messages, think=False, stream=True, keep_alive=-1):
		token = chunk.message.content or ""
		if first and token:
			print(f"[first token {(time.perf_counter() - t0):.2f}s]")
			first = False
		print(token, end="", flush=True)
		buf += token
		full += token
		# emit every complete sentence currently in the buffer
		while (m := SENTENCE_END.search(buf)):
			sentence, buf = buf[:m.end()].strip(), buf[m.end():]
			yield sentence

	if buf.strip():  # last sentence often has no trailing space
		yield buf.strip()
	print()
	print(f"time to generate response {(time.perf_counter() - t0):.2f}")
	messages.append({"role": "assistant", "content": full})


def speak_stream(sentences):
	"""TTS each sentence as it arrives and hand it to the face, which lip-syncs and plays it.
	face.speak() returns once a piece is rendered (faster than real time), so the next
	sentence is synthesised and rendered while the previous one is still playing."""
	t0 = time.perf_counter()
	first = True
	for sentence in sentences:
		for _, _, audio in pipeline(sentence, voice="am_adam"):
			if first:
				print(f"[first audio {(time.perf_counter() - t0):.2f}s]")
				first = False
			face.speak(audio, samplerate=24000)
	face.wait_until_idle()  # don't start listening while the face is still talking

def warm_up():
	"""Load every model once so the first real turn isn't slowed by loading."""
	t0 = time.perf_counter()
	mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=WHISPER_MODEL, language=WHISPER_LANGUAGE)
	t1 = time.perf_counter()
	ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": "hi"}],
		think=False, keep_alive=-1, options={"num_predict": 1})
	t2 = time.perf_counter()
	list(pipeline("Hi.", voice="af_heart"))
	t3 = time.perf_counter()
	print(f"warm-up: whisper {(t1 - t0):.2f}s, llm {(t2 - t1):.2f}s, tts {(t3 - t2):.2f}s")

def conversation():
	while face.running:
		audio = record_audio()
		result = transcribe_audio(audio)

		if not result['text'] or result['text'] == ".":
			continue

		if result["text"].rstrip(".!?").lower() in FINISH_PHRASES:
			break
		speak_stream(stream_response(result["text"]))
	face.close()  # closes the window, which ends the main thread


face = TalkingFace(avatar="me", work_dir=OUTPUT_DIR / "face")
face.start()
warm_up()

# macOS only lets the main thread draw windows, so the conversation runs in a background thread
threading.Thread(target=conversation, daemon=True).start()
face.run_window()
face.close()
