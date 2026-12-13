#!/usr/bin/env bash
# Start (or stop) the vendor's Tac3D-Core on Windows for each configured sensor, streaming to this WSL's UDP port.
#   bash deploy/tactile/start_tac3d_windows.sh start [SN ...]   # default: every config in data/tac3d/configs
#   bash deploy/tactile/start_tac3d_windows.sh stop
# Tac3D-Core runs on Windows because the sensor cameras are USB devices attached to Windows (4 x ~20 MB/s is too
# much for usbipd). One-time setup: the SDK unzipped to %USERPROFILE%\Tac3D and each sensor's config folder in
# Tac3D-SDK-v3.3.0\Tac3D-Core\windows-x86_64\config\ (this script copies missing configs from data/tac3d/configs).
# Each process's console output goes to %USERPROFILE%\Tac3D\logs\<SN>.log.
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=${TAC3D_PORT:-9988}
WIN_HOME=$(cd /mnt/c && cmd.exe /c "echo %USERPROFILE%" 2>/dev/null | tr -d '\r')
CORE_WIN="$WIN_HOME\\Tac3D\\Tac3D-SDK-v3.3.0\\Tac3D-Core\\windows-x86_64"
CORE_WSL=$(wslpath "$CORE_WIN")
LOGS_WIN="$WIN_HOME\\Tac3D\\logs"
WSL_IP=$(hostname -I | awk '{print $1}')

case "${1:-start}" in
  stop)
    (cd /mnt/c && powershell.exe -NoProfile -Command "Get-Process Tac3D -ErrorAction SilentlyContinue | Stop-Process -Force; 'stopped'") | tr -d '\r'
    ;;
  start)
    shift || true
    SNS=("$@")
    if [ ${#SNS[@]} -eq 0 ]; then mapfile -t SNS < <(ls data/tac3d/configs); fi
    [ -d "$CORE_WSL" ] || { echo "Tac3D-Core not found at $CORE_WIN (unzip the SDK to %USERPROFILE%\\Tac3D)"; exit 1; }
    mkdir -p "$(wslpath "$LOGS_WIN")"
    for sn in "${SNS[@]}"; do
      cp -r "data/tac3d/configs/$sn" "$CORE_WSL/config/"  # always refresh (configs may be re-registered)
      (cd /mnt/c && timeout 20 powershell.exe -NoProfile -Command "Start-Process -WindowStyle Hidden -WorkingDirectory '$CORE_WIN' \
        -FilePath '$CORE_WIN\\Tac3D.exe' -ArgumentList '-c','config\\$sn','-i','$WSL_IP','-p','$PORT' \
        -RedirectStandardOutput '$LOGS_WIN\\$sn.log' -RedirectStandardError '$LOGS_WIN\\$sn.err.log'") < /dev/null > /dev/null 2>&1 || true
      # (output to /dev/null: otherwise the started Tac3D.exe inherits this pipe and the caller never sees EOF)
      echo "started Tac3D-Core for $sn -> $WSL_IP:$PORT (log: $LOGS_WIN\\$sn.log)"
      sleep 4  # stagger camera opens (opening two at once once hung a Tac3D-Core at "Find device")
    done
    ;;
  *) echo "usage: $0 start [SN ...] | stop"; exit 2 ;;
esac
