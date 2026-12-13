"""Fit matched servo models from the existing physical right-hand recording."""

import math
from pathlib import Path
import sys

import numpy as np
import torch

STEP = Path(__file__).resolve().parent
sys.path.insert(0, str(STEP.parents[1] / "INSPIRE"))
from inspire_dynamics import servo_model as sm, servo_model_ext as ext
from inspire_dynamics.torch_kin import InspireKin

RUN = STEP.parent / "step_2/runs/right_hand_20261208_123213_067458/20261208_123214"
WEIGHTS = STEP / "right_hand_delay_models.pt"


def fit_models(output=WEIGHTS):
    fit = torch.load(RUN / "fits.pt", map_location="cpu", weights_only=True)
    with np.load(RUN / "explore.npz", allow_pickle=False) as archive:
        split = round(fit["fits"]["REG"][-1]["seconds"] / sm.DT)
        pose = torch.from_numpy(archive["P"][:split + 1])
        command = torch.from_numpy(archive["A"][:split])
        valid = torch.from_numpy(~archive["pause"][:split + 1] &
                                 (np.abs(archive["F"][:split + 1]).max(1) <= 200))
        lo, hi = (torch.from_numpy(archive[key]) for key in ("lo", "hi"))
    valid &= torch.from_numpy(InspireKin("cpu").penetration(pose) <= 0.0005)
    valid[0] = False
    starts = sm.windows(pose, command, valid)
    starts = starts[starts >= ext.KD]
    starts = starts[valid[starts[:, None] + torch.arange(-ext.KD, 0)].all(1)]
    train = ext.gather_ext(pose, command, starts)
    prior, _ = ext.from_base(fit["th_N0"][None])
    sigma = torch.tensor([math.log(1.5)] * 3 +
                         [math.log(3), math.log(1.5), 5, 5, 3, math.log(3)])
    result = {
        "source": str(RUN.relative_to(STEP.parents[1])),
        "training_steps": split,
        "training_windows": len(starts),
        "sigma": fit["sigma"],
        "variants": {},
    }
    for label, seed_delay in (("without_delay", 0.0), ("with_delay", 0.05)):
        switches = dict(use_delay=seed_delay > 0, use_bias=False, use_asym=False)
        initial, delay = ext.from_base(fit["fits"]["REG"][-1]["theta"], seed_delay)
        theta, delay, _ = ext.fit(initial, delay, [train], lo, hi, iters=300, batch=256,
                                  prior=prior, prior_sigma=sigma, prior_weight=1e-3, **switches)
        result["variants"][label] = dict(theta=theta, delay=delay, switches=switches)
        print(f"{label}: {delay.item() * 1000:.2f} ms", flush=True)
    staging = output.with_suffix(".tmp")
    torch.save(result, staging)
    staging.replace(output)


if __name__ == "__main__":
    torch.set_num_threads(2)
    fit_models()
