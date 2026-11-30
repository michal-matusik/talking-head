# Talking Head MVP: Design

*Version 1, 30 November 2026. Google Doc copy: [Talking Head MVP: Design](https://docs.google.com/document/d/16dioSvMuL4mEk1DlvH3blfavP6_t6Jvaz_-KClerXAA/edit)*

## Purpose

A voice companion that runs on a MacBook and answers through a realistic video of a human face. The user speaks, the system works out a reply, and a lip-synced video of the user's own face says the reply out loud. The aim is the feeling of talking to a person rather than to a chat window or a cartoon avatar.

The MVP covers the basic conversation loop only. Visual "bubbles" (augmented reality overlays) and reading the user's emotions from the webcam are planned extensions and are described at the end.

## Goals

- Hold a spoken back-and-forth conversation with a local language model.
- Show a realistic face, made from a short video of the user, whose mouth moves in sync with the spoken reply.
- Keep the face moving at all times (blinking, small head movement), including while the user is speaking and while a reply is being rendered.
- Prepare each avatar once in advance, so that per-reply work is limited to generating the mouth region.
- Run entirely on the Mac, with no paid services.

## Non-goals for the MVP

- Real-time rendering. A delay of a few seconds between the end of the user's sentence and the start of the reply is acceptable.
- Head and eyebrow movement that matches the meaning of the words. Movement comes from the recorded clip, not from the audio.
- Cartoon, Live2D or VRM avatars. Open-LLM-VTuber's avatar layer is not used.
- Voice cloning, AR overlays, webcam emotion reading, and the Claude API. All are listed under Extensions.

## Anti-goals

- A frozen face. If the face stops moving while waiting, the illusion breaks even if every other part works.

## Constraints

- **Hardware:** Apple Silicon MacBook with 48 GB unified memory. No NVIDIA GPU, so CUDA-only code must run through PyTorch's MPS backend or fall back to the CPU.
- **Language:** Python for the pipeline, since every chosen model has a Python implementation.
- **Face source:** the user's own face, recorded as two short phone videos (see Avatar preparation).
- **Builder:** the user implements the project themselves.

## Approaches considered

- **Realistic 3D head in the browser (TalkingHead library).** Real-time on a Mac and easy to control, but it looks like a game character rather than a real person. Not chosen.
- **Paid streaming avatar services (HeyGen, Tavus, Simli, D-ID).** Photoreal and live, but costs money per minute and sends the conversation to a third party. Not chosen.
- **Audio-driven whole-face models (SadTalker, Hallo, EchoMimic).** The whole face moves with the speech, but rendering takes minutes per sentence on a Mac. Not chosen for the MVP.
- **Real video of the user, with the mouth redrawn by MuseTalk (chosen).** Looks like real video. Natural face movement comes from the recording, and the heavy per-avatar work is cached, so each reply only needs the mouth generated. The cost is a few seconds of delay on a Mac, which is acceptable.

## System overview

The system has two phases. Avatar preparation runs once per avatar, ahead of time. The conversation loop runs on every turn.

**Avatar preparation (offline, once per avatar):**

1. Record a "talking" clip and a "listening" clip.
2. Run MuseTalk's avatar preparation on each clip: detect the face in every frame, crop it, build the mouth mask, and encode the frames into MuseTalk's latent form.
3. Save the results to disk, one folder per avatar.

**Conversation loop (every turn):**

1. The listening clip plays on a loop.
2. The microphone records the user. Voice activity detection decides when the user has finished speaking.
3. Speech-to-text turns the recording into text.
4. The language model writes a reply, streamed sentence by sentence.
5. Text-to-speech turns each sentence into audio.
6. MuseTalk generates mouth frames for that audio over the cached talking-clip frames.
7. The player plays the rendered frames with the audio, then returns to the listening loop.

```
ONCE PER AVATAR
  talking clip + listening clip ──► MuseTalk prepare ──► avatar cache on disk

EVERY TURN
  mic ──► Silero VAD ──► Whisper ──► Ollama ──► Kokoro ──► MuseTalk ──► player
                                                              ▲
                                                     avatar cache
  (listening clip loops in the player whenever the companion is not speaking)
```

## Software components

| Role | Software | Purpose | Notes for the Mac |
| --- | --- | --- | --- |
| Microphone capture | sounddevice (Python) | Records audio from the microphone. | Works natively. |
| End-of-speech detection | Silero VAD | Decides when the user has stopped talking, so the turn can end without a button. | Small model, runs on CPU. |
| Speech-to-text | Whisper: mlx-whisper, whisper.cpp or faster-whisper | Turns the user's speech into text. | mlx-whisper and whisper.cpp use the Apple GPU. faster-whisper runs on CPU only on a Mac. Choosing one is left to the builder. |
| Language model | Ollama with a local model | Writes the reply. A system prompt sets the companion's personality and asks for short, spoken-style answers. | 48 GB allows mid-size models. Choosing the model is left to the builder. Access goes through Ollama's HTTP API, so it can later be swapped for the Claude API. |
| Text-to-speech | Kokoro (Kokoro-82M) | Turns each reply sentence into audio. | Small and fast, runs locally. |
| Lip sync | MuseTalk | Redraws the lower half of the face to match the reply audio, over cached frames of the talking clip. | Built for NVIDIA GPUs. Must run with PyTorch MPS and `PYTORCH_ENABLE_MPS_FALLBACK=1`. This is the main technical risk. |
| Avatar cache | MuseTalk avatar preparation output on disk | Stores face crops, positions, masks and encoded frames for each clip, so they are not recomputed per reply. | One folder per avatar. |
| Player | To be chosen by the builder: an OpenCV window, or a local web page | Shows the listening loop, switches to rendered talking frames with synchronised audio, then switches back. | A web page makes the planned AR bubbles easier to add later. |
| Orchestrator | Python application written for this project | Connects all the parts, manages the turn order, and passes data between them. | Single process for the MVP. |

## Repositories to clone

MuseTalk is the only component that has to be cloned. The rest are installed as packages.

| Component | Repository | Notes |
| --- | --- | --- |
| MuseTalk | https://github.com/TMElyralab/MuseTalk | Clone next to this project, not inside it. Install into its own Python 3.10 environment, because its pinned PyTorch and OpenMMLab (`mmcv`, `mmdet`, `mmpose`) versions conflict with this project's Python 3.12. Model weights are on Hugging Face at https://huggingface.co/TMElyralab/MuseTalk and are fetched with the download script in the repository. |

Source code of the components installed as packages, for reference only:

- Silero VAD: https://github.com/snakers4/silero-vad
- mlx-whisper: https://github.com/ml-explore/mlx-examples (in the `whisper` folder)
- Kokoro: https://github.com/hexgrad/kokoro
- Ollama: https://github.com/ollama/ollama

## Avatar preparation

Each avatar is made from two clips of the user, recorded on a phone:

- **Talking clip, 20 to 30 seconds:** the user speaks naturally, with normal nods and eyebrow movement. What is said does not matter, because MuseTalk replaces the mouth.
- **Listening clip, 10 to 20 seconds:** mouth closed, small nods, blinking.

**Recording guidelines:** camera fixed on a stand, face looking at the camera, soft even light from the front, plain background, hands away from the face, mouth not covered.

Both clips should be trimmed so they loop smoothly, with the last frame close to the first. One to three avatars may be prepared. The avatar is selected at startup.

## Turn-taking and timing

- The listening clip plays whenever the companion is not speaking, which covers the wait while a reply renders.
- Replies are processed one sentence at a time. Rendering of the first sentence starts as soon as its audio exists, so the companion can start speaking before the whole reply is finished.
- Rendered frames follow the talking clip in order and continue looping through it for long replies.
- Switching between the listening and talking clips should not cause a visible jump. A short cross-fade or picking the closest-matching frame are options left to the builder.
- Interrupting the companion mid-reply is not part of the MVP.

## Memory estimate

Rough figures, to be checked on the real machine: Whisper 1 to 3 GB, Kokoro well under 1 GB, MuseTalk roughly 6 to 8 GB, local language model 5 to 20 GB depending on size. The total fits within 48 GB with room to spare.

## Risks

- **MuseTalk on Apple Silicon.** It may fail on missing MPS operations or NVIDIA-only dependencies, or be too slow. Mitigation: the first build step is to lip-sync one clip on the Mac before anything else is built. Fixes include the MPS CPU fallback, replacing custom CUDA kernels with standard PyTorch operations, and casting float64 to float32. If it is still unusable, rendering can move to a rented cloud GPU while the rest stays local.
- **Uncanny result.** The redrawn mouth may not match the skin, lighting or teeth of the rest of the face. Better recording conditions are the main fix.
- **Delay longer than a few seconds.** Mitigations: shorter replies, a smaller language model, and sentence-by-sentence processing.

## Build order

1. Run MuseTalk on the Mac and lip-sync a test audio file onto the talking clip.
2. Run avatar preparation and confirm that rendering from the cache is faster.
3. Build the conversation loop with audio only: microphone, VAD, Whisper, Ollama, Kokoro.
4. Build the player with the listening loop and the switch to rendered frames.
5. Connect the loop to MuseTalk and the player.
6. Tune timing and transitions.

## Left to the builder

- Which Whisper implementation and which Ollama model to use.
- Player technology (OpenCV window or local web page).
- How to transition between clips.
- Project layout, configuration format and avatar folder structure.
- The companion's personality and system prompt.

## Extensions after the MVP

- **Claude as the language model:** replace the Ollama call with the Anthropic API. This requires a separate, paid API key from the Anthropic Console.
- **Custom voice:** a voice-cloning text-to-speech model such as F5-TTS, or RVC (through Applio) applied after Kokoro.
- **AR bubbles:** the language model marks important moments with tags such as an image, fact or diagram request. The tags are removed before text-to-speech and drawn as bubbles around the face, timed to the sentence they belong to. Images come from Wikipedia or image search, diagrams from Mermaid.
- **Webcam emotion and gestures:** MediaPipe face and hand tracking turn the user's expressions and gestures into a short text note, such as "smiling, nodding", which is added to each message sent to the language model. Gestures can also act as commands, such as an open palm to stop the companion.
- **Interruption:** stop the reply when the user starts speaking.
- **Whole-face movement from audio:** audio-driven models such as Hallo or EchoMimic, if a GPU becomes available.
- **Animated photo avatars:** LivePortrait to make an avatar from a single photo plus a driving video, instead of a recording of the person.
