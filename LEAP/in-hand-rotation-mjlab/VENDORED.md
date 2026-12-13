# Vendored copy

Source: the Team06 project of ROB8103 (Autumn 2026), path `code/in-hand-rotation-mjlab`, commit `a5f6244` (2026-12-01).
It builds on the upstream `in-hand-rotation-mjlab` (commit `0ab03eb`).

Licences, kept with the code:
- the package: Apache License 2.0 (`LICENSE`);
- the LEAP hand model: MIT (`src/in_hand_rotation_mjlab/robots/leap_hand/xmls/LICENSE`).

## What is copied

The code only:
- `src/`, `scripts/`, `deploy/`, `tests/`;
- `pyproject.toml`, `uv.lock`;
- `README.md`, `LICENSE`, `.gitignore`.

Left out:
- `ckpts/`: trained policies and world models;
- `assets/`: the vendor SDK;
- `data/tac3d`: sensor recordings.

`data/` is an empty placeholder.

## Local edit (LEAP experiment 01)

`src/in_hand_rotation_mjlab/utils/plant.py`: `_ACTUATOR_KEYS` also records `model_name` and the per-joint `*_j` fields. With this, the
plant fingerprint of a run on an identified per-joint servo model (`LEAP/leap_cube/id_servo.py`) captures that model. Runs on Team06's
own plants record the same keys as before.

## Use

Create the environment with `uv sync --frozen` in this folder; it is ignored by git as `.venv/`. The policy used by experiment 02,
`proprio_mirror/model_2999.pt`, is not in this repository: it comes from the Team06 project's `code/models/`.
