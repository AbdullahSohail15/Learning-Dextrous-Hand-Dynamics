"""Demo: assemble the project demonstration video from labelled segments (Mac; needs imageio-ffmpeg and Pillow).

Every segment carries a permanent banner: SIMULATION (blue) or HARDWARE (red), the platform, and a line that states the human
intervention in that clip. Segments are listed in a JSON file (default: docs/demo_video_segments.json):
  {"kind": "card", "title": ..., "lines": [...], "seconds": 6}
  {"kind": "clip", "mode": "sim"|"hw", "src": path, "title": ..., "platform": ..., "human": ..., "caption": ...,
   "start": 0, "seconds": null, "speed": 1.0, "loops": 1}
  {"kind": "pair", "mode": "hw", "left": phone_video, "right": screen_recording, "left_start": 0, "right_start": 0, "seconds": 40, ...}
Missing source files are skipped with a warning, so the video can be built before the hardware clips exist.

Usage: .venv_mac/bin/python INSPIRE/scripts/demo/make_demo_video.py [--segments FILE] [--out ~/Downloads/demo.mp4]
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1920, 1080, 30
TOP, BOT = 104, 74                                   # banner and caption heights; content area in between
BG = (11, 17, 32); INK = (229, 231, 235); MUTED = (156, 163, 175)
MODE = {"sim": ("SIMULATION", (37, 99, 235)), "hw": ("HARDWARE", (220, 38, 38))}


def font(size, bold=False):
    for p in (["/System/Library/Fonts/Supplemental/Arial Bold.ttf"] if bold else []) + ["/System/Library/Fonts/Supplemental/Arial.ttf",
                                                                                         "/System/Library/Fonts/Helvetica.ttc"]:
        if os.path.exists(p): return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def overlay_png(seg, path):
    """Transparent 1920x1080 PNG: top banner (mode chip, title, platform, human intervention) and bottom caption."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    label, col = MODE[seg["mode"]]
    d.rectangle([0, 0, W, TOP], fill=BG + (255,)); d.rectangle([0, TOP - 6, W, TOP], fill=col + (255,))
    f1 = font(34, True); chip_w = d.textlength(label, font=f1) + 48
    d.rounded_rectangle([24, 18, 24 + chip_w, 72], radius=14, fill=col + (255,)); d.text((48, 24), label, font=f1, fill=(255, 255, 255))
    d.text((48 + chip_w, 20), seg.get("title", ""), font=font(34, True), fill=INK)
    d.text((48 + chip_w, 62), seg.get("platform", ""), font=font(22), fill=MUTED)
    hum = "Human intervention: " + seg.get("human", "none")
    f3 = font(22, True); tw = d.textlength(hum, font=f3)
    d.rounded_rectangle([W - tw - 56, 26, W - 24, 66], radius=10, fill=(31, 41, 55, 255)); d.text((W - tw - 40, 32), hum, font=f3, fill=(250, 204, 21))
    d.rectangle([0, H - BOT, W, H], fill=BG + (255,))
    d.text((32, H - BOT + 20), seg.get("caption", ""), font=font(26), fill=INK)
    im.save(path)


def card_png(seg, path):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); y = 300
    if seg.get("kicker"): d.text((160, y - 70), seg["kicker"], font=font(30, True), fill=(251, 146, 60))
    d.text((160, y), seg["title"], font=font(64, True), fill=INK); y += 120
    for ln in seg.get("lines", []):
        col = INK
        if ln.startswith("SIM:"): col = (96, 165, 250)
        if ln.startswith("HW:"): col = (248, 113, 113)
        d.text((160, y), ln, font=font(34), fill=col); y += 58
    im.save(path)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-1500:]); raise SystemExit("ffmpeg failed")


def fit(label, w=W, h=H - TOP - BOT):
    return f"{label}scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x0b1120"


def build(seg, i, tmp):
    out = str(Path(tmp) / f"seg{i:02d}.mp4"); enc = ["-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                                                      "-an", out]
    if seg["kind"] == "card":
        png = str(Path(tmp) / f"card{i}.png"); card_png(seg, png)
        run([FF, "-y", "-loop", "1", "-t", str(seg.get("seconds", 6)), "-i", png, "-vf", "format=yuv420p"] + enc); return out
    ov = str(Path(tmp) / f"ov{i}.png"); overlay_png(seg, ov); speed = float(seg.get("speed", 1.0))
    if seg["kind"] == "clip":
        src = ROOT / seg["src"] if not os.path.isabs(seg["src"]) else Path(seg["src"])
        if not src.exists(): print(f"  skip (missing): {src}"); return None
        inp = (["-stream_loop", str(int(seg.get("loops", 1)) - 1)] if seg.get("loops", 1) > 1 else []) + ["-ss", str(seg.get("start", 0))]
        if seg.get("seconds"): inp += ["-t", str(seg["seconds"] * speed)]
        fc = f"[0:v]setpts=PTS/{speed},fps={FPS},{fit('')}[c];color=0x0b1120:s={W}x{H}:r={FPS}[bg];[bg][c]overlay=0:{TOP}:shortest=1[b];[b][1:v]overlay=0:0"
        run([FF, "-y"] + inp + ["-i", str(src), "-i", ov, "-filter_complex", fc] + enc); return out
    if seg["kind"] == "pair":
        L, R = (Path(seg[k]) if os.path.isabs(seg[k]) else ROOT / seg[k] for k in ("left", "right"))
        if not (L.exists() and R.exists()): print(f"  skip (missing): {L if not L.exists() else R}"); return None
        ch = H - TOP - BOT; lw = int(seg.get("left_width", 820)); rw = W - lw - 12; t = str(seg.get("seconds", 30))
        fc = (f"[0:v]setpts=PTS-STARTPTS,fps={FPS},{fit('', lw, ch)}[l];[1:v]setpts=PTS-STARTPTS,fps={FPS},{fit('', rw, ch)}[r];"
              f"color=0x0b1120:s={W}x{H}:r={FPS}[bg];[bg][l]overlay=0:{TOP}:shortest=1[a];[a][r]overlay={lw + 12}:{TOP}:shortest=1[b];[b][2:v]overlay=0:0")
        run([FF, "-y", "-ss", str(seg.get("left_start", 0)), "-t", t, "-i", str(L), "-ss", str(seg.get("right_start", 0)), "-t", t, "-i", str(R),
             "-i", ov, "-filter_complex", fc] + enc); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--segments", default=str(ROOT / "docs/demo_video_segments.json"))
    ap.add_argument("--out", default=str(Path.home() / "Downloads/Inspire_demo_video.mp4")); ap.add_argument("--only", type=int, default=-1)
    a = ap.parse_args(); segs = json.loads(Path(a.segments).read_text())["segments"]
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for i, s in enumerate(segs):
            if a.only >= 0 and i != a.only: continue
            print(f"[{i:02d}] {s['kind']:5s} {s.get('mode', ''):3s} {s.get('title', '')}", flush=True); p = build(s, i, tmp)
            if p: parts.append(p)
        lst = Path(tmp) / "list.txt"; lst.write_text("".join(f"file '{p}'\n" for p in parts))
        run([FF, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest",
             "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", a.out])
    r = subprocess.run([FF, "-i", a.out], capture_output=True, text=True).stderr
    print("video:", a.out, [ln.strip() for ln in r.splitlines() if "Duration" in ln][0])


if __name__ == "__main__":
    main()
