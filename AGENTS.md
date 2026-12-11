# AGENTS.md

Guide for coding agents (Claude Code, Codex, Cursor, …) and the people driving them. Read this before changing code, running
experiments or touching the real hand. Human-facing documentation is in `README.md` and `docs/`; this file holds the working rules.

## What this repository is

A robot hand learns its own dynamics model from self-exploration, then plans and controls with it. Two controller stacks are
compared: **CEM-MPC**, and **RRT-Connect → iLQR-MPC + TVLQR → CBF safety filter (with hold-and-replan fallback)**.

| Folder | What | Runs on |
|---|---|---|
| `SHADOW/` | Shadow Dexterous Hand in Isaac Sim 4.2 / Isaac Lab 1.2: tendon model identified from scratch (exp 49), stacks on gestures (exp 50) and the cube (exps 51–54) | GPU, `ISAAC_PYTHON` |
| `INSPIRE/` | Inspire RH56 in simulation (exps 01–04b): servo–linkage model, closed-loop exploration, gestures, cube | GPU, `ISAAC_PYTHON` |
| `INSPIRE/scripts/real/`, `INSPIRE/inspire_dynamics/{real_hand,servo_model_ext,control_ext,gestures_real,grasp_model}.py` | the same pipeline on the **real** left RH56E2 over RS485 (exp 05) | CPU, Ubuntu VM, `~/inspire_venv` |
| `REAL_WORLD/` | RS485 driver (`rh56e2` CLI, safety layer, simulated hand, ROS 2 package) and the Mac + Lima VM setup | Mac + VM |
| `docs/` | installation, step-by-step commands per hand, real-world guide, method (equations); `docs/media/` = README GIFs/images | – |

`INSPIRE` imports shared code from `SHADOW` (RRT-Connect, iLQR/TVLQR, CBF helpers, `cpu_budget.py`); `INSPIRE/run_python.sh`
puts `../SHADOW` on `PYTHONPATH`. **A change to a shared `SHADOW/shadow_dynamics` module can change INSPIRE results too.** Check
both sides when you edit one.

## Where to find things

| Need | Look at |
|---|---|
| Commands for every step (explore → fit → benchmark → analyse → render) | `docs/shadow.md`, `docs/inspire.md`, `docs/real_world.md` |
| What each module/script does | `SHADOW/README.md`, `INSPIRE/README.md`, `REAL_WORLD/inspire_rh56e2_driver/README.md` |
| Why an experiment was run, its arms and pre-registered hypotheses | `*/experiments/NN_YYYY-MM-DD_<slug>.md` |
| What came out (numbers, tables, verdicts) | `*/result_summaries/YYYY-MM-DD_<slug>_results.md` |
| The maths (model, D-optimal design, CEM, RRT, iLQR/TVLQR, CBF, fallback) | `docs/method.md` |
| Recorded results / models used by the docs | `*/artifacts/expNN/...` (`results.json`, `fits.pt`, `model.json`, clip `.npz`) |

## Environments

| Name | Used for | How it is selected |
|---|---|---|
| Isaac (Isaac Sim 4.2.0.2 + Isaac Lab 1.2 @ `e00d625`, torch 2.4.0, Python 3.10) | every simulation script | `export ISAAC_PYTHON=...`; always launch through `SHADOW/run_python.sh` or `INSPIRE/run_python.sh` |
| Render (`SHADOW/.venv_viz`, `SHADOW/requirements-viz.txt`) | trace → MP4/GIF (viser + headless Chromium), analysis | `SHADOW/.venv_viz/bin/python`, `PLAYWRIGHT_BROWSERS_PATH=SHADOW/.playwright` |
| Real hand (`~/inspire_venv` in the VM: CPU torch + driver) | `INSPIRE/scripts/real/*`, `rh56e2` CLI, ROS 2 GUIs | `~/inspire_venv/bin/python` |

Full setup: `docs/installation.md` (simulation) and `docs/real_world.md` §1 (Mac + VM).

## Hard rules

1. **Licences are the user's decision.** Never set `OMNI_KIT_ACCEPT_EULA=YES`, or accept any licence, on the user's behalf. If Isaac
   stops at the EULA prompt, tell the user and let them accept it. The launchers deliberately do not accept it.
2. **Real hardware needs a human at the E-stop.**
   - Real-hand scripts refuse to move without `--at-bench` (meaning "an operator is at the E-stop"). Pass it **only** when the user
     says, in this session, that they are at the hand. Otherwise use `--fake` (simulated RS485 hand), which every real-hand script,
     GUI and ROS launch accepts.
   - Never arm the hand (`ARM`, `/rh56e2/arm`, `arm(confirm=True)`) on your own initiative.
   - Do not raise speed (`--sigma`), force (`FORCE_SET`, `force_backstop_g`) or closure (`MAX_CLOSURE`) limits, or set
     `hardware_verified` / `allow_unverified`, unless the user asks for that specific change.
   - Do not widen the driver's write whitelist (`ANGLE_SET`, `SPEED_SET`, `FORCE_SET`, `CLEAR_ERROR`). ID, baud rate, flash save
     and factory reset must stay refused (`REAL_WORLD/inspire_rh56e2_driver/inspire_rh56e2_driver/safety.py`).
   - Do not add silent serial reconnects. A lost link must raise (a reused pty name can belong to another program).
3. **Never overwrite results.** Scripts create their output folder with `mkdir(parents=True, exist_ok=False)` and fail if it exists.
   That is intended: choose a new `--output`. Do not delete or rewrite anything under `*/artifacts/` that a doc or table cites.
4. **One job per GPU.** Isaac jobs are heavy; do not start a second job, a render or a test on a GPU (or the CPUs) that a running
   job is using. Pick the GPU with `CUDA_VISIBLE_DEVICES` / the script's `--device`. On a shared machine, copy
   `SHADOW/cpu_limits.example.json` to `SHADOW/cpu_limits.json` to pin jobs to a CPU subset (optional; see `docs/installation.md` §3).
5. **Do not commit** (all are in `.gitignore`, keep it that way):
   - the Shadow Hand meshes `SHADOW/artifacts/viz_hand_model/` (NVIDIA asset, not redistributable; users export it with
     `SHADOW/scripts/train/export_shadow_viz_model.py`);
   - the dataset `SHADOW/artifacts/shadow_structured_v3/` (on Hugging Face: `robochad/shadow-hand-structured-v3`);
   - `INSPIRE/assets/inspire_hand/usd/` (generated), `*.mp4`, `logs/`, `demo_outputs/`, venvs, `.playwright/`;
   - large raw data in general (keep commits small; a single file over ~50 MB needs the owner's agreement);
   - credentials, tokens, absolute paths from your own machine.
6. **Keep the Inspire hand asset's licence.** Meshes come from dex-urdf (MIT, commit `f5e7132`); keep
   `INSPIRE/assets/inspire_hand/LICENSE.txt` with them.

## How we run experiments

Every experiment has a plan written **before** it runs and a results file written **after**:

1. Plan: `SHADOW/experiments/` or `INSPIRE/experiments/`, file `NN_YYYY-MM-DD_<slug>.md` (next free number; Inspire uses
   letter suffixes such as `04b` for follow-ups). Contents, as in the existing files: why, what changes, arms (controller /
   model / seeds / task set), **pre-registered hypotheses with numeric thresholds**, code touched, exact commands.
2. Run with a fresh output folder under `artifacts/expNN/...`; keep seeds and arguments in the command (most scripts also store
   them in `results.json`).
3. Results: `*/result_summaries/YYYY-MM-DD_<slug>_results.md`: tables, which hypotheses held, what was surprising, failures.
   Report negative results as plainly as positive ones; do not drop arms that lost.
4. If the headline numbers change, update the tables in `README.md` and the per-hand README, and the relevant `docs/*.md` section.

Comparisons are **paired** (same tasks and seeds across controllers). Success thresholds used throughout: gestures = final joint
(or servo) error < 2°; cube = goal orientation reached within the time cap. Keep these unless the experiment's plan says otherwise.

## Checks you can run without Isaac or the hand

```bash
# syntax of every Python file
python3 -c "import ast, subprocess; [ast.parse(open(f).read(), f) for f in subprocess.check_output(['git', 'ls-files', '*.py'], text=True).split()]; print('ok')"

# shell scripts parse
for f in $(git ls-files '*.sh'); do bash -n "$f" || echo "FAIL $f"; done

# driver: protocol vs the manual, driver vs the simulated hand (28 tests)
cd REAL_WORLD/inspire_rh56e2_driver && python -m pytest -q tests && cd -

# adaptive grasp against 5 simulated objects (needs the real-hand venv: torch + driver)
python INSPIRE/scripts/real/test_grasp_model_fake.py

# Inspire URDF preparation is reproducible (expect no diff)
cd INSPIRE && python scripts/setup/prepare_inspire_urdf.py && git diff --stat assets/ && cd -

# rendering pipeline (render venv)
cd INSPIRE && PLAYWRIGHT_BROWSERS_PATH=../SHADOW/.playwright ../SHADOW/.venv_viz/bin/python scripts/render/render_traces.py \
    --traces artifacts/exp03/clips/call_full.npz --output /tmp/render_check_$$ --name call_full --title "render check" && cd -
```

With Isaac available: `cd INSPIRE && ./run_demo.sh` (minutes) and `cd SHADOW && QUICK=1 ./run_demo.sh` (~75 min, needs step 0 of
`docs/shadow.md`) are the end-to-end checks.

## Code conventions

- Follow the style of the file you are in: compact NumPy/PyTorch, batched over environments/tasks (`E` or `N` leading dimension),
  short module docstrings that state the experiment, the equations and the **units**. Read the docstring before assuming units
  (angles, clearances and forces differ between modules and between logs and internals).
- Scripts are argparse CLIs whose defaults reproduce the documented run. Add new behaviour behind a flag with the old behaviour as
  the default, so earlier results stay reproducible.
- Models are fitted from data the hand collects itself, starting from kinematics (Shadow) or the spec sheet (Inspire). Do not read
  simulator ground truth inside identification or control code; ground truth belongs only in analysis scripts that score a fit.
- Controllers must stay real-time capable where they already are (Inspire stack ≈ 97 ms per 150 ms cycle on one CPU core); report
  timing when you change them.
- Keep the docs in sync: a new script gets a line in the per-hand README and a command in `docs/<hand>.md`.

## Git workflow

- Work on a branch and open a pull request against `main`; do not push to `main` directly unless the owner says so.
- One topic per commit, messages in the imperative ("Add …", "Fix …") with a short body saying what changed and why.
- Do not rewrite published history (no force-push to `main`).
- Before pushing: run the checks above that apply, and `git status` to make sure no ignored-class files (meshes, datasets, videos,
  logs) slipped in.

## When unsure

Ask the repository owner before: running anything on the real hand, changing a safety limit, deleting or regenerating cited
artifacts, changing a benchmark's task set or success threshold, or adding a dependency to the Isaac environment.
