#!/usr/bin/env bash
# Watch the four Tac3D cameras on Windows' USB and print every change (a camera dropping off or coming back), for
# finding loose fingertip connectors: run it, then flex / wiggle one finger and its cable at a time.
#   bash deploy/tactile/usb_watch.sh            # Ctrl+C to stop
# (Tac3D-Core may keep running; this only lists devices. A camera that comes back can still be in USB 1.1 "full
# speed" after a bad contact -- Tac3D then logs "image size: 160 x 120": reseat that connector.)
set -u
declare -A NAME=([YYQ2524032]=index [YYQ2524031]=middle [YYQ2524036]=ring [YYQ2524033]=thumb)
prev=""
echo "watching the Tac3D cameras (index, middle, ring, thumb); flex each finger and its cable in turn ..."
while true; do
  now=$(cd /mnt/c && powershell.exe -NoProfile -Command \
    "Get-PnpDevice -PresentOnly -InstanceId 'USB\VID_0BDA&PID_D571\YYQ*' -ErrorAction SilentlyContinue | ForEach-Object { \$_.InstanceId.Split('\')[2] }" \
    2>/dev/null | tr -d '\r' | sort | tr '\n' ' ')
  if [ "$now" != "$prev" ]; then
    line="$(date +%H:%M:%S) "
    for sn in YYQ2524032 YYQ2524031 YYQ2524036 YYQ2524033; do
      if [[ " $now " == *" $sn "* ]]; then line+=" ${NAME[$sn]}=ok"; else line+=" ${NAME[$sn]}=MISSING"; fi
    done
    echo "$line"
    prev=$now
  fi
  sleep 0.3
done
