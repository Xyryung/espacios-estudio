"""Convert a phone recording into the project's standard format.

  python tools/prepare_video.py raw/VID_2026.mp4 data/sessions/s01.mp4
  python tools/prepare_video.py raw/VID.mp4 data/sessions/s01.mp4 --start 5 --end 1205

What it fixes (docs/RECORDING.md):
  - variable frame rate -> constant (default 10 fps; the pipeline resamples to 2 fps by timestamp)
  - HEVC / odd containers -> H.264 mp4 that OpenCV reads everywhere
  - rotation metadata -> applied to the pixels (ffmpeg autorotates by default)
  - resolution -> height 480, width keeping the aspect ratio (1920x1080 -> 854x480)
  - audio -> removed (privacy and size)
Requires ffmpeg on PATH (Windows: winget install Gyan.FFmpeg).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--start", type=float, help="seconds to skip at the beginning")
    ap.add_argument("--end", type=float, help="stop at this second of the original")
    ap.add_argument("--crf", type=int, default=18, help="quality (lower = better, 18 is visually lossless)")
    a = ap.parse_args()

    ff = shutil.which("ffmpeg")
    if not ff:
        sys.exit("ffmpeg not found on PATH. Windows: winget install Gyan.FFmpeg (then reopen the terminal)")
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-hide_banner", "-y"]
    if a.start:
        cmd += ["-ss", str(a.start)]
    cmd += ["-i", a.src]
    if a.end:
        cmd += ["-t", str(a.end - (a.start or 0))]
    cmd += ["-vf", f"fps={a.fps},scale=-2:{a.height}", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf), "-pix_fmt", "yuv420p", a.dst]
    print(" ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode:
        sys.exit(r.returncode)

    import cv2
    cap = cv2.VideoCapture(a.dst)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"\nOK: {a.dst}  {w}x{h}  {fps:.1f} fps  {n} frames  ({n / fps if fps else 0:.0f} s)")
    print("Calibrate ROIs on THIS file (frame size must match): tools/calibrate_rois.py")


if __name__ == "__main__":
    main()
