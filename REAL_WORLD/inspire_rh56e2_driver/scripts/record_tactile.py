"""Read-only tactile recording: tare, then log per-patch max delta + pressed counts. Never moves the hand."""
import csv, sys, time
from inspire_rh56e2_driver import RH56E2
from inspire_rh56e2_driver import protocol as P

dur = float(sys.argv[1]) if len(sys.argv) > 1 else 90
out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/tactile_rec.csv"
h = RH56E2("/dev/ttyUSB0", timeout_s=0.3)
names = list(P.TACTILE)
base = {n: [0.0] * (P.tactile_nbytes(n) // 2) for n in names}
for _ in range(3):
    for n in names:
        base[n] = [b + v / 3 for b, v in zip(base[n], h.read_tactile(n))]
live = "--live" in sys.argv
peak = {n: 0 for n in names}
print("tared; recording", dur, "s", flush=True)
t0 = time.monotonic()
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["t", "patch", "max_delta", "n_gt30", "n_gt60", "n_gt100", "n_gt200", "sum_pos"])
    while time.monotonic() - t0 < dur:
        lines = [f"RECORDING {time.monotonic()-t0:5.0f}/{dur:.0f} s   press PALM, then each FINGER with the object", "",
                 f"{'patch':<8}{'rise now':>9}{'peak':>7}"]
        for n in names:
            d = [v - b for v, b in zip(h.read_tactile(n), base[n])]
            peak[n] = max(peak[n], max(d))
            lines.append(f"{n:<8}{max(d):>9.0f}{peak[n]:>7.0f}  " + "#" * min(40, int(max(max(d), 0) / 10)))
            w.writerow([f"{time.monotonic()-t0:.2f}", n, round(max(d)), *(sum(1 for x in d if x > k) for k in (30, 60, 100, 200)), round(sum(x for x in d if x > 0))])
        fh.flush()
        if live:
            print("\x1b[2J\x1b[H" + "\n".join(lines), flush=True)
print("done", h.stats, "peaks", {n: round(v) for n, v in peak.items()}, flush=True)
