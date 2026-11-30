"""
Records 5-second audio from devices microphone, transcribes it with whisper, prints text to cli, generates response with qwen3:14b on ollama, speaks the text back to user with kokoro
"""
import sounddevice as sd
from kokoro import KPipeline
import mlx_whisper
import soundfile as sf
from pathlib import Path
import ollama
import time
from silvero_vad import load_silvero_vad, VADIterator

messages = [
	{"role": "system", 
	"content": "You are a friendly companion. Reply in 1-2 short sentences, as if speaking out loud."
	}
]

start_time = time.perf_counter()

pipeline = KPipeline(lang_code="a")

BASE = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

FINISH_PHRASES = {"finish", "the end"}

def record_audio(seconds=5):
	print("recording starts now - start speaking")
	audio = sd.rec(int(seconds * 16000), samplerate=16000, channels=1, dtype="float32")
	sd.wait()
	print("recording finished - stop speaking")
	audio = audio[:,0]
	return audio
	
def transcribe_audio(audio):
	t0 = time.perf_counter()
	result = mlx_whisper.transcribe(
		audio,
		path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
	)
	t1 = time.perf_counter()
	result['text'] = result["text"].strip()

	print(result["text"])
	print(result["language"])
	print(result["segments"])
	print(f"time to transcribe {(t1 - t0):.2f}")
	return result


def generate_response(input):
	t0 = time.perf_counter()
	messages.append({"role": "user",
		"content": input["text"]	
	})

	response = ollama.chat(model="qwen3:14b", messages=messages, think=False)
	t1 = time.perf_counter()
	reply = response.message.content
	messages.append({"role": "assistant",
		"content": reply
	})
	print(reply)
	print(f"time to generate response {(t1 - t0):.2f}")
	return reply

def make_speech(text):
	t0 = time.perf_counter()
	for i, (graphemes, phonemes, output_audio) in enumerate(pipeline(text, voice="af_heart")):
		if i == 0:
			t1 = time.perf_counter()
			print(f"time to generate first sound {(t1 - t0):.2f}")
		sf.write(OUTPUT_DIR/f"out_{i}.wav", output_audio, 24000)
		sd.play(output_audio, samplerate=24000)
		sd.wait()
	
setup_time = time.perf_counter()

while True:
	
	audio  = record_audio()
	
	result = transcribe_audio(audio) 	

	if not result['text'] or result['text']  == ".":
		continue

	if result["text"].rstrip(".!?").lower() in FINISH_PHRASES:
		break
	reply = generate_response(result)

	make_speech(reply)

