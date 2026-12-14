"""Render the benchmark's measured right-hand joint traces side by side in MuJoCo."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parent))
from rh56_mujoco_benchmark import ACTUATED, META, build_model

CONTROLLERS = (("direct", "Direct control", "#f5a06b"),
               ("cem_mpc", "CEM-MPC", "#72bffd"), ("full", "Full stack", "#72d5a7"))
FPS = 15
PANEL_WIDTH = 384
PANEL_HEIGHT = 368
HEIGHT = 490
BACKGROUND = (17, 25, 39)


def font(size, bold=False):
    family = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / family
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)


def load_traces(folder, mode, controllers):
    traces = []
    for name, _, _ in controllers:
        source = folder / "experiment_results" / mode / name
        result = json.loads((source / "results.json").read_text())
        with np.load(source / "trace.npz", allow_pickle=False) as trace:
            time_s = trace["time_s"].copy()
            traces.append((time_s, np.radians(trace["measured_deg"]), trace["rmse_deg"].copy(), result["status"]))
    return traces


def pose_image(renderer, model, data, camera, options, indices, driven, angles):
    data.qpos[indices] = angles
    for dest, source, scale, offset in driven:
        data.qpos[dest] = angles[source] * scale + offset
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera, options)
    pixels = renderer.render()
    pixels[np.all(pixels == 0, axis=2)] = BACKGROUND
    return Image.fromarray(pixels)


def render_video(folder, label, mode, model, data, renderer, camera, options, ffmpeg, controllers):
    traces = load_traces(folder, mode, controllers)
    duration = max(tr[0][-1] for tr in traces)
    indices = [model.joint(name).qposadr.item() for name in ACTUATED]
    driven = [(model.joint(name).qposadr.item(), ACTUATED.index(rule["source"]), rule["multiplier"], rule["offset"])
              for name, rule in META["coupling"].items()]
    heading, caption, small = font(24, True), font(18, True), font(15)
    label_mode = "Physical joint trace replay" if mode == "physical" else "MuJoCo rehearsal replay"
    width = len(controllers) * PANEL_WIDTH
    canvas = Image.new("RGB", (width, HEIGHT), BACKGROUND)
    video = folder / "twin.mp4"
    temp = video.with_name("twin.rendering.mp4")
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for time_s in np.arange(0.0, duration + 0.65, 1 / FPS):
            canvas.paste(BACKGROUND, (0, 0, width, HEIGHT))
            draw = ImageDraw.Draw(canvas)
            draw.text((24, 13), f"{label} | Right Inspire RH56E2", font=heading, fill="#eff5fb")
            draw.text((24, 45), f"{label_mode}  ·  {min(time_s, duration):.2f} s", font=small, fill="#b4c4d4")
            for column, ((_, title, color), (stamps, poses, error, status)) in enumerate(zip(controllers, traces)):
                x = column * PANEL_WIDTH
                pose = np.array([np.interp(time_s, stamps, joint) for joint in poses.T])
                frame = pose_image(renderer, model, data, camera, options, indices, driven, pose)
                canvas.paste(frame, (x, 88))
                draw.text((x + 20, 69), title, font=caption, fill=color)
                label_error = np.interp(time_s, stamps, error)
                flag = f"  ·  {'passed' if status == 'complete' else 'stopped'}" if time_s >= stamps[-1] else ""
                draw.text((x + 20, 461), f"Joint RMSE {label_error:.2f}°{flag}", font=small, fill="#e7eef5")
                if column:
                    draw.line((x, 67, x, HEIGHT - 8), fill="#35455b", width=1)
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"ffmpeg failed to write {video}")
    temp.replace(video)
    print(video, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=STEP)
    parser.add_argument("--mode", choices=("physical", "mujoco"), default="physical")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--gesture", help="Only render the supplied gesture key")
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("install ffmpeg or pass --ffmpeg /path/to/ffmpeg")
    results = json.loads((args.folder / f"{args.mode}_summary.json").read_text())
    selected = set(results.get("controllers", [key for key, _, _ in CONTROLLERS]))
    controllers = [entry for entry in CONTROLLERS if entry[0] in selected]
    model = build_model()
    data = mujoco.MjData(model)
    model.geom_rgba[model.geom_group == 1] = (0.76, 0.82, 0.87, 1.0)
    model.vis.headlight.ambient[:] = (0.5, 0.5, 0.5)
    model.vis.headlight.diffuse[:] = (0.7, 0.7, 0.7)
    model.vis.headlight.specular[:] = (0.1, 0.1, 0.1)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = model.stat.center
    camera.distance = 0.46
    camera.azimuth = 135
    camera.elevation = -8
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    with mujoco.Renderer(model, width=PANEL_WIDTH, height=PANEL_HEIGHT) as renderer:
        for item in results["gestures"]:
            if args.gesture and item["name"] != args.gesture:
                continue
            if set(item["controllers"]) != selected:
                continue
            folder = args.folder / f"gesture_{item['number']:02d}_{item['name']}"
            if all((folder / "experiment_results" / args.mode / key / "trace.npz").is_file()
                   for key, _, _ in controllers):
                render_video(folder, item["label"], args.mode, model, data, renderer, camera, options, args.ffmpeg, controllers)


if __name__ == "__main__":
    main()
