"""Live per-patch tactile heatmaps and history for the RH56E2-T1."""
from collections import deque
from itertools import cycle
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FINGER_PATCHES = (("Tip", 3, 3, 3), ("Nail", 12, 8, 2), ("Pad", 10, 8, 1))
GROUPS = (
    ("Little", 3000, "pinky", FINGER_PATCHES),
    ("Ring", 3370, "ring", FINGER_PATCHES),
    ("Middle", 3740, "middle", FINGER_PATCHES),
    ("Index", 4110, "index", FINGER_PATCHES),
    ("Thumb", 4480, "thumb",
     (("Tip", 3, 3, 4), ("Nail", 12, 8, 3), ("Middle", 3, 3, 2), ("Pad", 12, 8, 1))),
    ("Palm", 4900, "palm", (("", 8, 14, None),)),
)
WINDOW = 10
BASELINE_SAMPLES = 8
NOISE_MARGIN = 5
STOPS = np.array(((20, 34, 62), (39, 103, 190), (39, 201, 196),
                  (245, 222, 89), (247, 138, 53), (230, 52, 70)))
PALETTE = np.stack([
    np.interp(np.arange(256), np.linspace(0, 255, len(STOPS)), STOPS[:, channel])
    for channel in range(3)
], axis=1).astype(np.uint8)


class TactileDisplay:
    display_note = "Taxel maps  ·  10 s peak history  ·  noise-filtered"

    def __init__(self, model, read, full_scale):
        self.model = model
        self.read = read
        self.full_scale = full_scale
        self.groups = cycle(GROUPS)
        self.baselines = {}
        self.noise_limits = {}
        self.patches = {}

    def update(self, group, baseline=False):
        name, address, mesh_prefix, specs = group
        count = sum(rows * cols for _, rows, cols, _ in specs)
        if baseline:
            samples = np.array([self.read(address, count * 2)
                                for _ in range(BASELINE_SAMPLES)], dtype=np.int32)
            center = np.rint(np.median(samples, axis=0)).astype(np.int32)
            self.baselines[name] = center
            self.noise_limits[name] = np.max(np.abs(samples - center), axis=0) + NOISE_MARGIN
            delta = np.zeros(count, dtype=np.int32)
        else:
            values = np.array(self.read(address, count * 2), dtype=np.int32)
            change = np.abs(values - self.baselines[name])
            delta = np.where(change > self.noise_limits[name], change, 0)
        offset = 0
        now = time.monotonic()
        for suffix, rows, cols, mesh_number in specs:
            label = f"{name} {suffix}".strip()
            geom = f"{mesh_prefix}_force_sensor_{mesh_number}_0" if mesh_number else "palm_force_sensor_0"
            end = offset + rows * cols
            grid = delta[offset:end].reshape(rows, cols)
            if not baseline:
                grid = self.filter_patch(label, grid, name, slice(offset, end), values[offset:end], now)
            offset = end
            if baseline:
                self.patches[label] = (geom, grid, deque())
            geom, _, history = self.patches[label]
            peak = int(grid.max())
            history.append((now, peak))
            while history and history[0][0] < now - WINDOW:
                history.popleft()
            self.patches[label] = (geom, grid, history)
            if baseline:
                print(f"{label}: {rows}×{cols} taxels", flush=True)

    def filter_patch(self, label, grid, group, region, raw, now):
        return grid

    def sample(self):
        self.update(next(self.groups))

    def colors(self):
        for geom, grid, _ in self.patches.values():
            color = PALETTE[min(255, int(grid.max()) * 255 // self.full_scale)]
            self.model.geom(geom).rgba[:3] = color / 255

    def render(self):
        image = Image.new("RGB", (520, 720), (13, 22, 36))
        draw = ImageDraw.Draw(image)
        title = ImageFont.load_default(size=22)
        font = ImageFont.load_default(size=13)
        draw.text((18, 12), "RH56E2 tactile", font=title, fill="white")
        draw.text((18, 40), self.display_note, font=font, fill="#b9cbdf")
        gradient = Image.fromarray(np.tile(PALETTE, (8, 1, 1)))
        image.paste(gradient, (18, 65))
        draw.text((18, 75), "0", font=font, fill="#b9cbdf")
        draw.text((240, 75), f"{self.full_scale}+", font=font, fill="#b9cbdf")
        now = time.monotonic()
        for index, (label, (_, grid, history)) in enumerate(self.patches.items()):
            column, row = divmod(index, 9)
            x, y = 14 + 251 * column, 100 + 67 * row
            draw.rounded_rectangle((x, y, x + 242, y + 60), radius=7, fill="#1a293e")
            peak = int(grid.max())
            draw.text((x + 8, y + 4), label, font=font, fill="white")
            draw.text((x + 232, y + 4), str(peak), anchor="rt", font=font, fill="#d6e7f8")
            indices = np.minimum(grid * 255 // self.full_scale, 255)
            heatmap = Image.fromarray(PALETTE[indices]).resize((49, 32), Image.Resampling.NEAREST)
            image.paste(heatmap, (x + 8, y + 22))
            left, top, right, bottom = x + 66, y + 22, x + 232, y + 54
            draw.rectangle((left, top, right, bottom), fill="#101a2a")
            draw.line((left, (top + bottom) / 2, right, (top + bottom) / 2), fill="#304359")
            points = [
                (left + (right - left) * max(0, 1 - (now - stamp) / WINDOW),
                 bottom - (bottom - top) * min(1, value / self.full_scale))
                for stamp, value in history if now - stamp <= WINDOW
            ]
            if len(points) > 1:
                draw.line(points, fill="#73ebcf", width=2)
        return image


class TactileWindow:
    def __init__(self):
        self.directory = TemporaryDirectory(prefix="rh56-tactile-")
        self.frame = Path(self.directory.name) / "dashboard.png"
        self.next_frame = 0
        self.process = subprocess.Popen([
            str(Path(sys.prefix) / "bin/python"), __file__, str(self.frame),
        ])

    def update(self, display):
        now = time.monotonic()
        if now < self.next_frame or self.process.poll() is not None:
            return
        self.next_frame = now + 0.1
        temporary = self.frame.with_suffix(".tmp")
        display.render().save(temporary, format="PNG", compress_level=1)
        temporary.replace(self.frame)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.directory.cleanup()


def show_dashboard(frame):
    import tkinter as tk

    from PIL import ImageTk

    root = tk.Tk()
    root.title("RH56E2 tactile dashboard")
    width, height = 520, 720
    x = max(0, root.winfo_screenwidth() - width - 32)
    root.geometry(f"{width}x{height}+{x}+36")
    panel = tk.Label(root, text="Waiting for tactile data…", bg="#0d1624", fg="white")
    panel.pack(fill="both", expand=True)
    last_frame = None

    def refresh():
        nonlocal last_frame
        if not frame.parent.exists():
            root.destroy()
            return
        if frame.exists():
            stamp = (frame.stat().st_mtime_ns, panel.winfo_width(), panel.winfo_height())
            if stamp != last_frame:
                with Image.open(frame) as image:
                    image.thumbnail((max(1, stamp[1]), max(1, stamp[2])),
                                    Image.Resampling.LANCZOS)
                    panel.image = ImageTk.PhotoImage(image)
                panel.configure(image=panel.image, text="")
                last_frame = stamp
        root.after(66, refresh)

    root.after(0, refresh)
    root.mainloop()


if __name__ == "__main__":
    show_dashboard(Path(sys.argv[1]))
