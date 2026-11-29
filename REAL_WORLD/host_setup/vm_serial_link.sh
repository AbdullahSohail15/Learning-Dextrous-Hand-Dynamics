#!/bin/bash
# Run INSIDE the VM: keeps /dev/ttyUSB0 connected to the Mac's RS485 adapter (needs mac_serial_bridge.py on the Mac).
# Reconnects if the bridge or the adapter drops. Ctrl-C removes the link. The baud rate is set on the Mac side.
PORT="${1:-5555}"; LINK="${2:-/dev/ttyUSB0}"
trap 'sudo rm -f "$LINK"; exit 0' INT TERM
while true; do
  echo "$(date +%T) linking $LINK -> host.lima.internal:$PORT"
  sudo socat -d pty,link="$LINK",raw,echo=0,mode=666 tcp:host.lima.internal:"$PORT",nodelay
  echo "$(date +%T) link dropped; retrying in 1 s"; sleep 1
done
