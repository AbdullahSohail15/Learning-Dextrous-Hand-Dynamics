#!/usr/bin/env python3
"""Expose the Mac's USB-RS485 adapter to the Ubuntu VM over a local TCP socket.

Apple's virtualization framework (used by Lima/vz) cannot pass USB devices to a VM,
so this bridge forwards raw serial bytes. Inside the VM, `vm_serial_link.sh` turns
the socket back into /dev/ttyUSB0.

Standard library only (works with macOS /usr/bin/python3). Listens on 127.0.0.1
only, so the hand is never reachable from the network.

    python3 mac_serial_bridge.py                      # auto-detect adapter, 115200 8N1
    python3 mac_serial_bridge.py --device /dev/cu.usbserial-XXXX --baud 115200
"""
import argparse
import glob
import os
import select
import socket
import sys
import termios
import time
import tty

BAUDS = {9600: termios.B9600, 19200: termios.B19200, 38400: termios.B38400,
         57600: termios.B57600, 115200: termios.B115200, 230400: termios.B230400}


def open_serial(path, baud):
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(fd)
    attrs = termios.tcgetattr(fd)
    attrs[2] &= ~(termios.PARENB | termios.CSTOPB | termios.CSIZE | termios.CRTSCTS)
    attrs[2] |= termios.CS8 | termios.CLOCAL | termios.CREAD
    attrs[4] = attrs[5] = BAUDS[baud]
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--baud", type=int, default=115200, choices=sorted(BAUDS))
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()

    def find_device():
        if args.device:
            return args.device if os.path.exists(args.device) else None
        found = sorted(glob.glob("/dev/cu.usbserial-*") + glob.glob("/dev/cu.usbmodem*"))
        return found[0] if found else None

    def wait_for_device():
        warned = False
        while True:
            dev = find_device()
            if dev:
                try:
                    return dev, open_serial(dev, args.baud)
                except OSError as exc:
                    print(f"cannot open {dev}: {exc}; retrying", flush=True)
            elif not warned:
                print("waiting for the USB-RS485 adapter (/dev/cu.usbserial-*) ...", flush=True)
                warned = True
            time.sleep(1.0)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    fd = None
    try:
        while True:
            if fd is None:
                dev, fd = wait_for_device()
                print(f"Bridging {dev} @ {args.baud} 8N1 <-> tcp://127.0.0.1:{args.port}  (Ctrl-C to stop)", flush=True)
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"VM connected from {addr}", flush=True)
            termios.tcflush(fd, termios.TCIOFLUSH)
            try:
                while True:
                    r, _, _ = select.select([conn, fd], [], [])
                    if conn in r:
                        data = conn.recv(4096)
                        if not data:
                            break
                        os.write(fd, data)
                    if fd in r:
                        data = os.read(fd, 4096)
                        if data:
                            conn.sendall(data)
            except (ConnectionResetError, BrokenPipeError):
                pass
            except OSError as exc:  # adapter unplugged / lost power
                print(f"USB adapter lost ({exc}); dropping VM link and waiting for it to return", flush=True)
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
            finally:
                conn.close()
                print("VM disconnected; waiting for reconnect", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if fd is not None:
            os.close(fd)
        srv.close()


if __name__ == "__main__":
    main()
