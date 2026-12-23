"""Render server: keeps MuseTalk loaded and lip-syncs audio onto a prepared avatar on request.

Run from the MuseTalk folder, in the env with the newer PyTorch:

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-fp16/bin/python -m scripts.render_server --avatar sun --use_float16 --taesd

The avatar must be prepared first with scripts.realtime_inference (preparation: True).

Protocol (TCP, localhost). The client sends one JSON line per request:
    {"cmd": "info"}                                  -> JSON line {"frames", "fps", "width", "height"}
    {"cmd": "idle"}                                  -> JSON line {"frames": N}, then N frames
    {"cmd": "render", "wav": PATH, "start_frame": K} -> JSON line {"frames": N}, then N frames
Each frame is a 4-byte big-endian length followed by JPEG bytes.
Frame i of a render uses avatar frame (K + i) % cycle_length, so the head motion continues
from wherever the player currently is. "idle" is the avatar lip-synced to silence (mouth
closed) for one full cycle; it is rendered once and cached in the avatar folder.
"""
import argparse
import glob
import json
import os
import pickle
import queue
import socket
import struct
import tempfile
import threading
import time

import cv2
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperModel

from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.blending import get_image_blending
from musetalk.utils.device import get_device
from musetalk.utils.preprocessing import read_imgs
from musetalk.utils.utils import datagen, load_all_model

FPS = 25


def _sorted_images(folder):
    files = glob.glob(os.path.join(folder, "*.[jpJP][pnPN]*[gG]"))
    return sorted(files, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


class Renderer:
    def __init__(self, avatar_dir, use_float16, taesd, batch_size, jpeg_quality, ref_frame: int | None = -1):
        self.avatar_dir = avatar_dir
        self.avatar = os.path.basename(os.path.normpath(avatar_dir))
        self.batch_size = batch_size
        self.jpeg_quality = jpeg_quality
        self.device = get_device()

        vae, unet, pe = load_all_model(
            unet_model_path="models/musetalkV15/unet.pth",
            vae_type="sd-vae",
            unet_config="models/musetalkV15/musetalk.json",
            device=self.device,
        )
        if use_float16:
            pe, vae.vae, unet.model = pe.half(), vae.vae.half(), unet.model.half()
        self.pe = pe.to(self.device)
        vae.vae = vae.vae.to(self.device)
        unet.model = unet.model.to(self.device)
        if taesd:
            vae.use_tiny_decoder(device=self.device, dtype=unet.model.dtype)
        self.vae, self.unet = vae, unet
        self.timesteps = torch.tensor([0], device=self.device)
        self.weight_dtype = unet.model.dtype

        self.audio_processor = AudioProcessor(feature_extractor_path="models/whisper")
        whisper_dtype = torch.float32 if self.device.type == "mps" else self.weight_dtype
        self.whisper = WhisperModel.from_pretrained("models/whisper").to(self.device, whisper_dtype).eval()
        self.whisper.requires_grad_(False)

        # Prepared avatar material (made once by scripts.realtime_inference)
        self.latents = torch.load(os.path.join(avatar_dir, "latents.pt"), weights_only=False)
        with open(os.path.join(avatar_dir, "coords.pkl"), "rb") as f:
            self.coords = pickle.load(f)
        with open(os.path.join(avatar_dir, "mask_coords.pkl"), "rb") as f:
            self.mask_coords = pickle.load(f)
        self.frames = read_imgs(_sorted_images(os.path.join(avatar_dir, "full_imgs")))
        self.masks = read_imgs(_sorted_images(os.path.join(avatar_dir, "mask")))
        self.cycle = len(self.frames)
        self.height, self.width = self.frames[0].shape[:2]

        # Each latent is [masked face (4 ch) | reference face (4 ch)]. By default the reference is
        # the same source frame, so its mouth leaks into the output: with silent audio the avatar
        # mimes whatever the person in the source video was saying. Use one closed-mouth frame as
        # the reference everywhere (MuseTalk is trained with a reference from another frame).
        if ref_frame is None or ref_frame >= 0:
            self.ref_frame = ref_frame
        else:
            self.ref_frame = self.closed_mouth_frame()
        if self.ref_frame is not None:
            ref = self.latents[min(self.ref_frame, len(self.latents) - 1)][:, 4:].clone()
            for lat in self.latents:
                lat[:, 4:] = ref
            print(f"reference (closed-mouth) frame: {self.ref_frame}", flush=True)

    def closed_mouth_frame(self):
        """Index of the source frame whose mouth looks most closed (fewest dark pixels in the
        mouth area), skipping washed-out frames such as fades."""
        n = min(len(self.latents), self.cycle // 2 or self.cycle)  # second half mirrors the first
        stats = []
        for i in range(n):
            x1, y1, x2, y2 = [int(v) for v in self.coords[i]]
            if x2 <= x1 or y2 <= y1:
                continue
            face = cv2.cvtColor(self.frames[i][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
            h, w = face.shape
            mouth = face[int(h * .62):int(h * .88), int(w * .3):int(w * .7)]
            stats.append((i, float((mouth < 0.5 * np.median(face)).mean()), float(face.std())))
        if not stats:
            return None
        typical_contrast = np.median([s for _, _, s in stats])
        usable = [(dark, i) for i, dark, s in stats if s > 0.7 * typical_contrast]
        return min(usable or [(d, i) for i, d, _ in stats])[1]

    def count_frames(self, wav_path):
        info = sf.info(wav_path)
        return int(info.frames / info.samplerate * FPS)

    @torch.no_grad()
    def render(self, wav_path, start_frame, on_frame):
        """Lip-sync wav_path; calls on_frame(jpeg_bytes) for every output frame, in order."""
        features, length = self.audio_processor.get_audio_feature(wav_path, weight_dtype=self.weight_dtype)
        chunks = self.audio_processor.get_whisper_chunk(
            features, self.device, self.weight_dtype, self.whisper, length,
            fps=FPS, audio_padding_length_left=2, audio_padding_length_right=2,
        )
        n = len(chunks)
        faces = queue.Queue()

        # Pasting the mouth into the full frame runs on the CPU, in parallel with the GPU work
        def blend_worker():
            for i in range(n):
                face = faces.get()
                idx = (start_frame + i) % self.cycle
                frame = self.frames[idx]
                x1, y1, x2, y2 = self.coords[idx]
                try:
                    face = cv2.resize(face.astype(np.uint8), (x2 - x1, y2 - y1))
                    frame = get_image_blending(frame.copy(), face, self.coords[idx], self.masks[idx], self.mask_coords[idx])
                except Exception:
                    pass  # no face found in this source frame: show it unchanged
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                on_frame(jpg.tobytes())

        worker = threading.Thread(target=blend_worker)
        worker.start()
        for whisper_batch, latent_batch in datagen(chunks, self.latents, self.batch_size,
                                                    delay_frame=start_frame, device=self.device):
            audio_features = self.pe(whisper_batch.to(self.device))
            latent_batch = latent_batch.to(self.device, self.weight_dtype)
            pred = self.unet.model(latent_batch, self.timesteps, encoder_hidden_states=audio_features).sample
            for face in self.vae.decode_latents(pred):
                faces.put(face)
        worker.join()
        return n

    def idle_frames(self):
        """The avatar with a closed mouth for one full cycle, cached as JPEGs."""
        cache = os.path.join(self.avatar_dir, f"idle_frames_q{self.jpeg_quality}_ref{self.ref_frame}.pkl")
        if os.path.exists(cache):
            with open(cache, "rb") as f:
                return pickle.load(f)
        print(f"rendering idle loop ({self.cycle} frames, first time only)...")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, np.zeros(int(16000 * (self.cycle + 1) / FPS), dtype=np.float32), 16000)
        frames = []
        self.render(tmp.name, 0, frames.append)
        os.unlink(tmp.name)
        frames = frames[: self.cycle]
        with open(cache, "wb") as f:
            pickle.dump(frames, f)
        return frames


def send_json(conn, obj):
    conn.sendall((json.dumps(obj) + "\n").encode())


def send_frame(conn, jpg):
    conn.sendall(struct.pack(">I", len(jpg)) + jpg)


def handle(conn, renderer):
    reader = conn.makefile("rb")
    for line in reader:
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "info":
            send_json(conn, {"avatar": renderer.avatar, "frames": renderer.cycle, "fps": FPS,
                             "width": renderer.width, "height": renderer.height})
        elif cmd == "idle":
            frames = renderer.idle_frames()
            send_json(conn, {"frames": len(frames)})
            for jpg in frames:
                send_frame(conn, jpg)
        elif cmd == "render":
            t0 = time.perf_counter()
            n = renderer.count_frames(req["wav"])
            send_json(conn, {"frames": n})
            sent = [0]

            def on_frame(jpg):
                if sent[0] < n:  # never send more frames than announced
                    send_frame(conn, jpg)
                    sent[0] += 1

            renderer.render(req["wav"], int(req.get("start_frame", 0)), on_frame)
            while sent[0] < n:  # pad if the model produced one frame fewer than announced
                send_frame(conn, renderer.idle_frames()[(req.get("start_frame", 0) + sent[0]) % renderer.cycle])
                sent[0] += 1
            print(f"rendered {n} frames ({n / FPS:.1f}s of video) in {time.perf_counter() - t0:.2f}s")
        else:
            send_json(conn, {"error": f"unknown cmd {cmd!r}"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--avatar", default="sun", help="avatar id prepared under results/v15/avatars/")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--jpeg_quality", type=int, default=90)
    parser.add_argument("--use_float16", action="store_true")
    parser.add_argument("--taesd", action="store_true")
    parser.add_argument("--ref_frame", type=int, default=-1,
                        help="source frame used as the mouth reference for every frame; -1 = pick a closed-mouth frame automatically")
    parser.add_argument("--per_frame_ref", action="store_true",
                        help="original MuseTalk behaviour: each frame is its own reference (mouth follows the source video)")
    args = parser.parse_args()

    avatar_dir = os.path.join("results", "v15", "avatars", args.avatar)
    if not os.path.exists(os.path.join(avatar_dir, "latents.pt")):
        raise SystemExit(f"avatar {args.avatar!r} is not prepared ({avatar_dir}); run scripts.realtime_inference with preparation: True")

    renderer = Renderer(avatar_dir, args.use_float16, args.taesd, args.batch_size, args.jpeg_quality,
                        ref_frame=None if args.per_frame_ref else args.ref_frame)
    renderer.idle_frames()  # make sure the idle loop exists before accepting clients

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(f"READY avatar={args.avatar} {renderer.width}x{renderer.height} cycle={renderer.cycle} on {args.host}:{args.port}", flush=True)
        while True:
            conn, _ = server.accept()
            with conn:
                try:
                    handle(conn, renderer)
                except (ConnectionResetError, BrokenPipeError):
                    pass
            print("client disconnected", flush=True)


if __name__ == "__main__":
    main()
