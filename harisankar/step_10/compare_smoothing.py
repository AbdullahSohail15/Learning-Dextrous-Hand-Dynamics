"""Compare the waypoint limit with unmodified and rate-limited CEM-MPC."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

STEP = Path(__file__).resolve().parent
STEP8 = STEP.parent / "step_8"
sys.path.insert(0, str(STEP8))
from benchmark_gestures import choices
from compare_three_controllers import Setup, Simulation, execute_sequence, follow_reference

LABELS = {"original": "Original", "waypoint": "Waypoint limit", "rate": "Rate limit"}
RATE_DEG_S = 60.0
REVERSAL_DEG = 1.0
SEED = 10
METRICS = {
    "reversals": "Measured joint reversals",
    "final_rmse_deg": "Final joint RMSE (deg)",
    "settling_s": "Settling time (s)",
    "clearance_mm": "Minimum modeled thumb clearance (mm)",
    "failure": "Failure fraction",
}
TITLES = {"mujoco": "MuJoCo · CEM-MPC", "physical_archive": "Physical archive · CEM-MPC",
          "physical_full_archive": "Physical archive · Full stack"}


def passthrough(command, _previous, _reference):
    return command


def reversal_count(angles):
    counts = []
    for joint in angles.T:
        direction = 0
        low = high = joint[0]
        count = 0
        for angle in joint[1:]:
            if direction == 0:
                low, high = min(low, angle), max(high, angle)
                if angle - low >= REVERSAL_DEG:
                    direction = 1
                elif high - angle >= REVERSAL_DEG:
                    direction = -1
            elif direction == 1:
                high = max(high, angle)
                if high - angle >= REVERSAL_DEG:
                    direction, low = -1, angle
                    count += 1
            else:
                low = min(low, angle)
                if angle - low >= REVERSAL_DEG:
                    direction, high = 1, angle
                    count += 1
        counts.append(count)
    return counts


def metrics(time, measured, errors, clearances, status):
    if not len(time):
        return dict.fromkeys(("reversals", "final_rmse_deg", "settling_s", "clearance_mm")) | {"failure": 1}
    failed = status != "complete"
    outside = np.flatnonzero(errors >= 2.0)
    # Start of the final uninterrupted interval in the same 2-degree band.
    settle_index = int(outside[-1] + 1) if len(outside) else 0
    settling = float(time[settle_index] - time[0]) if not failed and settle_index < len(time) else None
    counts = reversal_count(measured)
    return dict(reversals=sum(counts), reversals_by_joint=counts,
                final_rmse_deg=float(errors[-1]), settling_s=settling,
                clearance_mm=float(np.min(clearances)), failure=int(failed))


def archived(controller="cem_mpc"):
    for case in sorted(STEP8.glob("gesture_[0-9]*")):
        for variant, parent in (("original", STEP8), ("waypoint", STEP8 / "feedback_fix")):
            path = parent / case.name / "experiment_results/physical" / controller
            result = json.loads((path / "results.json").read_text())
            with np.load(path / "trace.npz", allow_pickle=False) as trace:
                time, measured, errors, clearance = (trace[k] for k in
                    ("time_s", "measured_deg", "rmse_deg", "thumb_clearance_mm"))
                outcomes = metrics(time, measured, errors, clearance, result["status"])
                yield dict(gesture=case.name, repeat=0, policy=variant, controller=controller, status=result["status"],
                           start_deg=measured[0].tolist(), goal_deg=trace["phase_targets_deg"][0].tolist(),
                           source=str((path / "trace.npz").relative_to(STEP.parent)), **outcomes)


def simulate(repeats, folder):
    torch.set_num_threads(1)
    setup, rng = Setup(), np.random.default_rng(SEED)
    env = Simulation(setup)
    traces = {}
    records = []
    for case in choices(setup):
        gesture = f"gesture_{case['number']:02d}_{case['name']}"
        start, goal = (setup.mapping.p_of_raw_hw(case[k]) for k in ("start_raw", "target_raw"))
        for repeat in range(repeats):
            seed = case["number"] + 100 * repeat
            for order, policy in enumerate(rng.permutation(list(LABELS)), 1):
                # Reset the plant and use the same CEM sampling seed within the block.
                pose = env.ready(start)
                projection = follow_reference if policy == "waypoint" else passthrough
                limit = RATE_DEG_S if policy == "rate" else None
                status, rows, _, _ = execute_sequence(
                    setup, env, "cem_mpc", pose, seed, tasks=((case["label"], goal),),
                    cem_projection=projection, command_rate_deg_s=limit)
                if env.contacts:
                    status = f"stopped: {env.contacts} MuJoCo contact substeps"
                arrays = list(map(np.asarray, zip(*rows))) if rows else [np.empty(0)] * 7
                time, measured, command, _, clearance, errors, _ = arrays
                outcomes = metrics(time, measured, errors, clearance, status)
                key = f"{gesture}_{repeat:02d}_{policy}"
                traces[key] = np.column_stack((time, measured, command, clearance, errors)) if rows else np.empty((0, 15))
                records.append(dict(gesture=gesture, repeat=repeat, policy=policy, order=order, seed=seed,
                                    status=status, start_deg=np.degrees(start).tolist(),
                                    goal_deg=np.degrees(goal).tolist(), trace_key=key, **outcomes))
        print(f"{case['label']}: {repeats} paired blocks", flush=True)
    np.savez_compressed(folder / "mujoco_traces.npz", **traces)
    return records


def paired(records, reference, resample_gestures):
    groups = {}
    for row in records:
        groups.setdefault((row["gesture"], row["repeat"]), {})[row["policy"]] = row
    rng = np.random.default_rng(SEED)
    results = {}
    for metric in METRICS:
        differences = {}
        for (gesture, _), group in groups.items():
            a, b = group["waypoint"][metric], group[reference][metric]
            # Compare only completed pairs for continuous performance outcomes.
            if metric != "failure" and (group["waypoint"]["failure"] or group[reference]["failure"]):
                continue
            if a is not None and b is not None:
                differences.setdefault(gesture, []).append(a - b)
        if not differences:
            results[metric] = dict(pairs=0, mean_difference=None, ci95=None)
            continue
        arrays = [np.asarray(v, dtype=float) for v in differences.values()]
        if resample_gestures:
            values = np.asarray([a.mean() for a in arrays])
            distribution = rng.choice(values, (10000, len(values)), replace=True).mean(1)
        else:
            # Bootstrap matched repeats within each of the fixed gestures.
            distribution = np.mean([rng.choice(a, (10000, len(a)), replace=True).mean(1) for a in arrays], axis=0)
        results[metric] = dict(pairs=sum(map(len, arrays)), gestures=len(arrays),
                               mean_difference=float(np.mean([a.mean() for a in arrays])),
                               ci95=np.quantile(distribution, [0.025, 0.975]).tolist())
    return results


def make_plots(folder, mode, records, comparisons):
    labels = [label for label in LABELS if any(x["policy"] == label for x in records)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        data = [[r[metric] for r in records if r["policy"] == p and r[metric] is not None] for p in labels]
        if metric == "failure":
            stops = [sum(d) for d in data]
            bars = ax.bar(range(1, len(labels) + 1), stops, color="#245b85")
            ax.bar_label(bars, padding=4)
            ax.set_ylim(0, max(stops, default=0) + 1)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            title = "Stops or failures (count)"
        else:
            ax.boxplot(data)
        ax.set_xticks(range(1, len(labels) + 1), [LABELS[p] for p in labels])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    axes.flat[-1].set_visible(False)
    fig.suptitle(TITLES[mode])
    fig.savefig(folder / f"{mode}_metrics.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        for index, (ref, table) in enumerate(comparisons.items()):
            row = table[metric]
            if row["pairs"]:
                lo, hi = row["ci95"]
                ax.plot([lo, hi], [index, index], color="#245b85", linewidth=2)
                ax.scatter(row["mean_difference"], index, color="#245b85", zorder=3)
        ax.set_yticks(range(len(comparisons)), [f"vs {LABELS[p]}" for p in comparisons])
        ax.axvline(0, color="#707070", linestyle=":", linewidth=1)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(title)
    axes.flat[-1].set_visible(False)
    fig.suptitle(f"{TITLES[mode]} | Waypoint limit minus comparison | Paired 95% intervals")
    fig.savefig(folder / f"{mode}_paired.png", dpi=160)
    plt.close(fig)


def save_report(folder, mode, records, baselines, *, resample_gestures=False):
    comparisons = {ref: paired(records, ref, resample_gestures) for ref in baselines}
    report = dict(mode=mode, reversal_threshold_deg=REVERSAL_DEG,
                  rate_limit_deg_s=RATE_DEG_S if mode == "mujoco" else None,
                  trials=records, paired_differences=comparisons)
    if mode == "physical_full_archive":
        interrupt = STEP8 / "feedback_fix/interrupted_victory_return/summary.json"
        report["session_stops"] = [{"gesture": "Victory", "stage": "return to near-open",
                                    "reason": json.loads(interrupt.read_text())["stop_reason"],
                                    "source": str(interrupt.relative_to(STEP.parent))}]
    (folder / f"{mode}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    make_plots(folder, mode, records, comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=STEP / "results")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two simulation repeats")
    args.output.mkdir(parents=True, exist_ok=True)
    for mode, controller in (("physical_archive", "cem_mpc"), ("physical_full_archive", "full")):
        save_report(args.output, mode, list(archived(controller)), ("original",), resample_gestures=True)
    save_report(args.output, "mujoco", simulate(args.repeats, args.output), ("original", "rate"))
    print(f"Results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
