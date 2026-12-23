#!/usr/bin/env bash
# Turn a video of a person into a MuseTalk avatar the talking head can use.
#
# Usage:  scripts/prepare_avatar.sh <video file> [avatar name] [options]
# Example: scripts/prepare_avatar.sh ~/Downloads/my_clip.mov me
#
# Without an avatar name, the video's file name is used (my_clip.mov -> my_clip).
# Without --start/--end, the whole video is used.
#
# Options, for longer videos or videos with more than the one person:
#   --start TIME     use the video from this time   (seconds or HH:MM:SS, e.g. 75 or 1:15)
#   --end TIME       ...up to this time
#   --crop W:H:X:Y   keep only a W x H pixel box whose top-left corner is at X,Y
#                    (in the original video's pixels; keep the person's head and shoulders in it)
#   --preview        don't prepare anything: save a picture of the first frame with the crop
#                    drawn on it, and the video size, so you can adjust --crop first
#
# Example: scripts/prepare_avatar.sh interview.mp4 anna --start 1:15 --end 1:45 --crop 600:800:900:100 --preview
#
# It converts the video to 720p / 25 fps, prepares the avatar once (face detection,
# masks, encoded frames), and writes a short test video so you can check the result.
# Then use it with: uv run talking-head --avatar <avatar name>
#
# Run scripts/setup_musetalk.sh first. MuseTalk is expected at ~/github/MuseTalk; set MUSETALK_DIR to use another location.
set -euo pipefail

MUSETALK_DIR="${MUSETALK_DIR:-$HOME/github/MuseTalk}"

usage() {
    echo "Usage: $0 <video file> [avatar name] [--start TIME] [--end TIME] [--crop W:H:X:Y] [--preview]"
    echo "Example: $0 ~/Downloads/my_clip.mov me"
    exit 1
}
[ $# -lt 1 ] && usage
VIDEO="$1"
shift
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then
    NAME="$1"
    shift
else
    # default: the video's file name without extension, with unusual characters replaced by _
    NAME="$(basename "$VIDEO")"
    NAME="${NAME%.*}"
    NAME="$(printf '%s' "$NAME" | tr -c 'A-Za-z0-9_-' '_')"
    echo "No avatar name given; using '$NAME'."
fi
START_AT="" END_AT="" CROP="" PREVIEW=0
while [ $# -gt 0 ]; do
    case "$1" in
        --start)   START_AT="${2:?--start needs a time}"; shift 2 ;;
        --end)     END_AT="${2:?--end needs a time}"; shift 2 ;;
        --crop)    CROP="${2:?--crop needs W:H:X:Y}"; shift 2 ;;
        --preview) PREVIEW=1; shift ;;
        *)         echo "Unknown option: $1"; usage ;;
    esac
done
if [ -n "$CROP" ] && [[ ! "$CROP" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]]; then
    echo "Error: --crop must look like W:H:X:Y, e.g. 600:800:900:100 (got: $CROP)"
    exit 1
fi

# ---- check the inputs ----
if [ ! -f "$VIDEO" ]; then
    echo "Error: video not found: $VIDEO"
    exit 1
fi
if [[ ! "$NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Error: avatar name may only contain letters, numbers, - and _ (got: $NAME)"
    exit 1
fi
if [ ! -x "$MUSETALK_DIR/.venv/bin/python" ]; then
    echo "Error: MuseTalk environment not found at $MUSETALK_DIR/.venv (run scripts/setup_musetalk.sh)"
    exit 1
fi
command -v ffmpeg >/dev/null || { echo "Error: ffmpeg is not installed (brew install ffmpeg)"; exit 1; }

VIDEO="$(cd "$(dirname "$VIDEO")" && pwd)/$(basename "$VIDEO")"   # absolute path, before we cd

# time range and crop as ffmpeg arguments
TRIM_ARGS=(-hide_banner)   # never empty: macOS's bash 3.2 errors on empty arrays under set -u
[ -n "$START_AT" ] && TRIM_ARGS+=(-ss "$START_AT")
[ -n "$END_AT" ] && TRIM_ARGS+=(-to "$END_AT")
CROP_FILTER=""
[ -n "$CROP" ] && CROP_FILTER="crop=$CROP,"

# ---- preview: show the first frame with the crop box, then stop ----
if [ "$PREVIEW" -eq 1 ]; then
    SIZE=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$VIDEO")
    OUT="$(pwd)/preview_$NAME.jpg"
    if [ -n "$CROP" ]; then
        IFS=: read -r CW CH CX CY <<< "$CROP"
        DRAW="drawbox=x=$CX:y=$CY:w=$CW:h=$CH:color=red:t=6"
    else
        DRAW="null"
    fi
    PREVIEW_AT=(-hide_banner)
    [ -n "$START_AT" ] && PREVIEW_AT+=(-ss "$START_AT")
    ffmpeg -y -v error "${PREVIEW_AT[@]}" -i "$VIDEO" -vframes 1 -vf "$DRAW" "$OUT"
    echo "Video size: $SIZE (width x height). Crop box drawn in red, if given."
    echo "Preview saved: $OUT   (open it with: open \"$OUT\")"
    echo "Adjust --crop until the red box holds only this person's head and shoulders, then run again without --preview."
    exit 0
fi

DURATION=""   # with --start/--end the trimmed length is checked after conversion instead
if [ -z "$START_AT$END_AT" ]; then
    DURATION=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$VIDEO" | cut -d. -f1)
fi
if [ -z "$DURATION" ]; then
    :
elif [ "$DURATION" -lt 10 ]; then
    echo "Warning: the video is only ${DURATION}s long; 20-30 s gives more natural head movement."
elif [ "$DURATION" -gt 60 ]; then
    echo "Warning: the video is ${DURATION}s long; preparation will be slow. 20-30 s is enough."
fi

cd "$MUSETALK_DIR"
AVATAR_DIR="results/v15/avatars/$NAME"

# ---- an avatar with this name already exists? ----
if [ -d "$AVATAR_DIR" ]; then
    read -r -p "Avatar '$NAME' already exists. Replace it? (y/n) " answer
    if [ "$answer" != "y" ]; then
        echo "Cancelled."
        exit 0
    fi
    rm -rf "$AVATAR_DIR"
fi

# ---- step 2: convert to 720p, 25 fps, no audio ----
echo "==> Converting video to 720p / 25 fps..."
mkdir -p data/video
# -ss/-to before -i: fast and exact enough for picking a section. The crop happens before scaling.
ffmpeg -y -v error "${TRIM_ARGS[@]}" -i "$VIDEO" -vf "${CROP_FILTER}scale=-2:720,fps=25" -an -c:v libx264 -crf 18 -pix_fmt yuv420p "data/video/$NAME.mp4"
CLIP_LEN=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "data/video/$NAME.mp4" | cut -d. -f1)
echo "    clip is ${CLIP_LEN}s long"
if [ "${CLIP_LEN:-0}" -lt 5 ]; then
    echo "Error: the clip is under 5 s. Check --start / --end."
    exit 1
fi

# ---- step 3: prepare the avatar ----
CONFIG="configs/inference/prepare_$NAME.yaml"
cat > "$CONFIG" <<EOF
$NAME:
 preparation: True
 bbox_shift: 0
 video_path: "data/video/$NAME.mp4"
 audio_clips:
     audio_0: "data/audio/yongen.wav"
EOF

LOG="results/prepare_$NAME.log"
mkdir -p results
echo "==> Preparing avatar '$NAME' (finds the face in every frame; a few minutes)..."
echo "    log: $MUSETALK_DIR/$LOG"
START=$(date +%s)
if ! PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.realtime_inference \
        --inference_config "$CONFIG" \
        --unet_model_path models/musetalkV15/unet.pth \
        --unet_config models/musetalkV15/musetalk.json \
        --version v15 --batch_size 8 --taesd > "$LOG" 2>&1; then
    echo "Error: preparation failed. Last lines of the log:"
    tail -n 15 "$LOG"
    exit 1
fi

if [ ! -f "$AVATAR_DIR/latents.pt" ]; then
    echo "Error: preparation finished but $AVATAR_DIR/latents.pt is missing. See $MUSETALK_DIR/$LOG"
    exit 1
fi
if grep -q "list index out of range\|no face" "$LOG"; then
    echo "Warning: some frames may have no detectable face. Check the test video carefully."
fi

echo
echo "Done in $(( $(date +%s) - START ))s."
echo "Check the test video:  open \"$MUSETALK_DIR/$AVATAR_DIR/vid_output/audio_0.mp4\""
echo "Then talk to it:  uv run talking-head --avatar $NAME"
echo "(If you run the render server yourself, restart it with --avatar $NAME.)"
