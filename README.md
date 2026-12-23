# Talking Head

A local voice companion for Apple Silicon Macs that answers through a realistic, lip-synced video of a real person's face. You speak, a local language model writes a reply, and a video avatar made from a short phone clip says it out loud. There are no paid services and no cloud calls.

<p align="center">
  <img src="docs/assets/demo.webp" width="440" alt="The avatar answering a question, with its mouth moving in sync with the speech">
</p>
<p align="center"><em>Asked "Why do we see faces in clouds?". The head movement is a recording of me; the mouth, voice and words are generated on the laptop.<br><a href="docs/assets/demo.mp4">Watch the full answer with sound (22 s)</a></em></p>

> Status: working MVP. The full loop of voice, text, reply, speech and lip-synced face runs end to end on an M3 Max MacBook. It renders at 37 FPS (1.5x real time) and starts answering about 2 s after your recording ends ([benchmark](#benchmark)).

## What it does

- **Hands-free turns.** Silero VAD detects when you stop talking, so you never press a button.
- **On-device speech-to-text.** mlx-whisper runs on the Apple GPU (about 50 ms for a 6 s clip with `base.en`).
- **Local LLM.** Ollama (`qwen3:14b` by default) streams the reply, which is cut into sentences as it arrives.
- **Natural speech.** Kokoro-82M synthesises each sentence as soon as it is complete.
- **Photoreal lip sync.** MuseTalk redraws the mouth region over cached frames of the avatar video. When the avatar is not speaking it plays a closed-mouth idle loop, so the face never freezes.
- **Avatar from any video.** One script turns a phone clip (trimmed and cropped) into a reusable avatar.

## How it works

```mermaid
flowchart LR
    mic[Microphone] --> vad[Silero VAD]
    vad --> stt[mlx-whisper]
    stt --> llm[Ollama LLM<br/>streamed]
    llm -- sentence by sentence --> tts[Kokoro TTS]
    tts --> face[TalkingFace]
    face <-- TCP: render request / JPEG frames --> srv[MuseTalk render server<br/>separate Python 3.10 env, MPS]
    cache[(Avatar cache<br/>latents, masks, crops)] --> srv
    face --> win[OpenCV window + speaker]
```

**Two phases:**

1. **Avatar preparation (once per avatar).** `scripts/prepare_avatar.sh` converts a clip to 720p at 25 fps, then runs MuseTalk's preparation step: it detects the face in every frame, builds the mouth masks and encodes the frames to latents. All of this is cached on disk.
2. **Conversation loop (every turn).** Mic, VAD, Whisper, LLM, TTS and MuseTalk run in sequence, and the result plays back. Each reply only needs its mouth frames generated.

## Implementation highlights

- **The audio device is the master clock.** `AudioClock` keeps one output stream open and uses the sound card's `outputBufferDacTime` to work out which sample is leaving the speaker *right now*. The window then shows frame `k = heard_seconds × 25`. Output buffering and device latency are therefore included automatically, and lips stay in sync even when rendering jitters. `AV_OFFSET_MS` adds a manual correction, for example for Bluetooth headphones.
- **Pipelined streaming.** The LLM output is split on sentence boundaries with a regex. Each sentence goes to TTS, and its audio goes to the render server. `face.speak()` returns as soon as a sentence's frames have arrived (rendering runs faster than real time), so sentence *n+1* is synthesised and rendered while sentence *n* is still playing.
- **Seamless idle/speech transitions.** Each utterance starts at a predicted position in the avatar's frame cycle (the current position plus a lead estimate, or right after the queued speech). After an utterance ends, the idle loop resumes from the frame after the last spoken one, so the head movement never jumps.
- **Pre-buffering and graceful degradation.** Playback starts once 8 frames (one render batch) are buffered. If the renderer falls behind, the last frame is held instead of stalling the audio.
- **Process isolation for MuseTalk.** MuseTalk pins old versions of PyTorch and OpenMMLab that conflict with this project's Python 3.12. It therefore runs as a separate [render server](renderer/render_server.py) in its own Python 3.10 environment, using fp16 and TAESD on MPS. `TalkingFace` starts the server if it isn't running, keeps the models loaded between turns, and talks to it over a small line-delimited JSON plus length-prefixed JPEG protocol on localhost.
- **MuseTalk on Apple Silicon.** Upstream assumes CUDA. [A small patch](renderer/musetalk-mac.patch) adds device selection, keeps Whisper in float32 on MPS, loads the landmark models only when needed, and adds the TAESD decoder.
- **A mouth that really closes.** MuseTalk normally uses each source frame as its own mouth reference, so with silent audio the avatar mimes whatever the person was saying in the clip. The render server finds the frame with the most closed mouth and uses it as the reference everywhere.
- **macOS threading constraint.** Only the main thread may draw windows on macOS. The OpenCV render loop therefore owns the main thread and the conversation runs in a background thread.
- **Warm-up pass.** Whisper, the LLM (`keep_alive=-1`) and Kokoro are loaded once at startup, so the first real turn isn't slowed by model loading.

## Design decisions

The approaches considered and the reasoning behind each choice are written up in [docs/talking-head-mvp-design.md](docs/talking-head-mvp-design.md). In short:

| Option | Why not chosen / why chosen |
| --- | --- |
| 3D browser head (TalkingHead) | Real-time, but looks like a game character |
| Paid streaming avatars (HeyGen, Tavus, D-ID…) | Photoreal, but costs money per minute and sends the conversation to a third party |
| Audio-driven whole-face models (SadTalker, Hallo) | Minutes of rendering per sentence on a Mac |
| **Real video plus a MuseTalk mouth (chosen)** | Looks like real video, head movement comes from the recording, and only the mouth is generated per reply |

## Tech stack

Python 3.12 · uv · mlx-whisper · Silero VAD · Ollama (Qwen3 14B) · Kokoro-82M · MuseTalk v1.5 (PyTorch MPS, fp16, TAESD) · OpenCV · sounddevice · ffmpeg

## Getting started

**Requirements:** an Apple Silicon Mac (developed on an M3 Max with 48 GB), [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), and ffmpeg (`brew install ffmpeg`).

1. **Install this project.**
   ```bash
   git clone https://github.com/michal-matusik/talking-head.git
   cd talking-head
   uv sync
   ollama pull qwen3:14b
   ```
2. **Install the renderer.** This clones [MuseTalk](https://github.com/TMElyralab/MuseTalk) to `~/github/MuseTalk` (or `MUSETALK_DIR`), applies the Apple Silicon patch, creates its two Python 3.10 environments and downloads about 4 GB of weights. It compiles mmcv, so allow several minutes and have the Xcode command line tools installed.
   ```bash
   scripts/setup_musetalk.sh
   ```
3. **Create an avatar** from a 20 to 30 s video of a face looking at the camera. Only use footage of yourself or of someone who has agreed to it.
   ```bash
   scripts/prepare_avatar.sh clip.mov me --preview                 # check the crop box first
   scripts/prepare_avatar.sh clip.mov me --start 0:05 --end 0:35 --crop 600:800:900:100
   ```
4. **Run.**
   ```bash
   uv run talking-head --avatar me
   ```
   Talk when you see `listening...`. Say "finish" or "the end" to stop, or press `q`/`Esc` in the window. `--llm` picks another Ollama model and `--voice` another Kokoro voice.

**Configuration (environment variables):**

| Variable | Default | Purpose |
| --- | --- | --- |
| `WHISPER_MODEL` | `mlx-community/whisper-base.en-mlx` | Speech-to-text model (trade speed for accuracy) |
| `MUSETALK_DIR` | `~/github/MuseTalk` | Location of the MuseTalk checkout |
| `AV_OFFSET_MS` | `0` | Delay the picture relative to the audio (positive = later) |

## Benchmark

Measured on an Apple M3 Max with 48 GB, macOS 26.7.3 and `qwen3:14b`:

| Measurement | Result |
| --- | --- |
| Render speed, 1080×720 | 37 FPS |
| Speedup over 25 FPS playback | 1.48x |
| Recording finished to first audible speech | median 2.24 s (1.91 to 2.74 s, 3 questions) |
| Lip-sync error, median / 95th percentile | 10 ms / 16 ms |
| Refreshes that held a frame because rendering was behind | 0 of 1185 |
| Transcribing a 5.8 s clip: `base.en` / `small.en` / `large-v3-turbo` | 48 / 111 / 275 ms |

- **Latency** covers Whisper, the LLM, Kokoro and the first rendered batch. It excludes the 0.5 s of silence the VAD waits for before ending a recording, and it grows with the length of the reply's first sentence.
- **Lip-sync error** compares the audio device's clock with the middle of the frame on screen. A 25 FPS picture is up to 20 ms off by nature. The delay of the display itself and any inaccuracy in MuseTalk's mouth shapes are not included.

To reproduce it (under two minutes, does not use the microphone):

```bash
uv run scripts/benchmark.py --avatar me
```

## Tests

```bash
uv run pytest
```

The player is tested against a fake render server and a fake audio clock, so the sync, queueing and idle/speech transitions are checked without a GPU, sound card or window. CI runs the tests and the linter on Linux, without the models.

## Project structure

```
src/talking_head/
  app.py         conversation loop: VAD → Whisper → Ollama → Kokoro → face
  face.py        TalkingFace: render-server client, audio clock, 25 fps player
  text.py        sentence splitting for the streamed reply
renderer/
  render_server.py      keeps MuseTalk loaded and streams lip-synced frames over TCP
  musetalk-mac.patch    makes MuseTalk run on Apple Silicon
scripts/
  setup_musetalk.sh     install MuseTalk, the patch and the model weights
  prepare_avatar.sh     video → MuseTalk avatar (trim, crop, preview, prepare)
  benchmark.py          the measurements in this README
tests/
docs/
  talking-head-mvp-design.md   design doc: goals, approaches, architecture, risks
```

## Roadmap

From the design doc: Claude API as the language model, voice cloning (F5-TTS / RVC), AR "bubbles" around the face for images, facts and diagrams, webcam emotion and gesture input via MediaPipe, interrupting the companion mid-reply, and whole-face motion from audio.

## License

[MIT](LICENSE). The files in `renderer/` build on [MuseTalk](https://github.com/TMElyralab/MuseTalk), also MIT ([its license](renderer/LICENSE-MuseTalk)). Model weights have their own licenses.
