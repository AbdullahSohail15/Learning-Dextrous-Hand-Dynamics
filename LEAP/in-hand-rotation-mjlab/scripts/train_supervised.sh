#!/usr/bin/env bash
# Run scripts/train.py and resume it from its newest checkpoint whenever it dies (WSL "CUDA error 999" GPU resets)
# or stops writing its log for --stall-min minutes. Each attempt is a new run directory <run-name>_a<k>; checkpoints
# keep the iteration numbering, so the newest model_N.pt over all attempts is the resume point.
#
#   setsid nohup scripts/train_supervised.sh --task Mjlab-Leap-Right-Tac3D-HandCube-Rotate \
#       --experiment leap_right_tactile_cube_rotate --run-name tac3d_ppo --iterations 4000 \
#       -- --env.scene.num-envs 4096 > outputs/train/tac3d_ppo_supervisor.log 2>&1 < /dev/null & disown
#
# Everything after "--" goes to train.py on every attempt. Per-attempt logs: outputs/train/<run-name>_a<k>.log.
# Re-running the same command (e.g. after a reboot) resumes from the newest checkpoint and continues the numbering.
set -u
cd "$(dirname "$0")/.."

TASK= EXP= RUN= ITERS= SAVE=25 STEPS=32 STALL_MIN=15 MAX_ATTEMPTS=30
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK=$2; shift 2 ;;
    --experiment) EXP=$2; shift 2 ;;
    --run-name) RUN=$2; shift 2 ;;
    --iterations) ITERS=$2; shift 2 ;;
    --save-interval) SAVE=$2; shift 2 ;;
    --steps-per-env) STEPS=$2; shift 2 ;;
    --stall-min) STALL_MIN=$2; shift 2 ;;
    --max-attempts) MAX_ATTEMPTS=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[[ -n $TASK && -n $EXP && -n $RUN && -n $ITERS ]] || { echo "need --task --experiment --run-name --iterations"; exit 2; }
EXTRA=("$@")
ROOT=logs/rsl_rl/$EXP
mkdir -p outputs/train "$ROOT"

log() { echo "[$(date '+%F %T')] $*"; }

# newest checkpoint over this run's attempts: prints "<iteration> <run dir name>"
latest_ckpt() {
  local best=-1 dir=
  for f in "$ROOT"/*_"$RUN"_a*/model_*.pt; do
    [[ -e $f ]] || continue
    local n=${f##*/model_}; n=${n%.pt}
    if (( n > best )); then best=$n; dir=$(basename "$(dirname "$f")"); fi
  done
  echo "$best $dir"
}

gpu_ok() {
  timeout 120 uv run --frozen python -c "import torch; torch.zeros(1, device='cuda').sum().item()" >/dev/null 2>&1
}

# continue the attempt numbering of an earlier supervisor of this run (e.g. after the machine restarted)
K0=$(ls outputs/train/"${RUN}"_a*.log 2>/dev/null | sed -n "s/.*_a\([0-9]*\)\.log$/\1/p" | sort -n | tail -1)
K0=${K0:-0}
for (( k = K0 + 1; k <= K0 + MAX_ATTEMPTS; k++ )); do
  read -r N DIR < <(latest_ckpt)
  if (( N + 1 >= ITERS )); then log "done: model_$N in $DIR"; exit 0; fi
  for w in 1 2 3 4 5 6; do gpu_ok && break; log "GPU not ready, waiting 60 s"; sleep 60; done
  ARGS=(--agent.run-name "${RUN}_a$k" --agent.save-interval "$SAVE")
  if (( N >= 0 )); then
    ARGS+=(--agent.resume True --agent.load-run "$DIR" --agent.load-checkpoint "model_$N.pt"
           --agent.max-iterations $(( ITERS - N - 1 )) --resume-env-step-count $(( (N + 1) * STEPS )))
    log "attempt $k: resuming from $DIR/model_$N.pt"
  else
    ARGS+=(--agent.max-iterations "$ITERS")
    log "attempt $k: starting from scratch"
  fi
  L=outputs/train/${RUN}_a$k.log
  MUJOCO_GL=egl setsid uv run --frozen python scripts/train.py "$TASK" "${ARGS[@]}" "${EXTRA[@]}" > "$L" 2>&1 < /dev/null &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y "$L") ))
    if (( age > STALL_MIN * 60 )); then
      log "attempt $k: log silent for ${age}s, killing"
      kill -- -$PID 2>/dev/null; sleep 10; kill -9 -- -$PID 2>/dev/null
    fi
  done
  wait $PID; rc=$?
  log "attempt $k exited with $rc ($(grep -a -m1 -o 'CUDA error[^(]*' "$L" || echo 'no CUDA error'))"
  sleep 30
done
log "gave up after $MAX_ATTEMPTS attempts"
exit 1
