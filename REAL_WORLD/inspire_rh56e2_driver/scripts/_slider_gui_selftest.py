"""Drive the slider GUI programmatically against a running (fake) hand_node."""
import threading, time, tkinter as tk
import rclpy
from rclpy.executors import SingleThreadedExecutor
from inspire_rh56e2_driver import DriverConfig, JointMap
from inspire_rh56e2_ros.slider_gui import App, Bridge

CFG = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "config/rh56e2_first_motion.json")
rclpy.init(); b = Bridge(); ex = SingleThreadedExecutor(); ex.add_node(b)
threading.Thread(target=ex.spin, daemon=True).start()
root = tk.Tk(); app = App(root, b, JointMap(DriverConfig.load(CFG)), 0.7, 15.0)
log = []
def pct(): return [round(p) for p in app.pct_from_q(b.q)]
def step(t, fn):
    root.after(int(t * 1000), fn)
step(1.5, lambda: log.append(("disarmed, sliders follow", pct(), [v.get() for v in app.vars], app.armed)))
step(2.0, app.on_arm)
step(3.0, lambda: log.append(("armed", app.armed, b.node_armed())))
step(3.1, lambda: [app.vars[k].set(60) for k in (2, 3)])          # index, middle -> 60 % closed
step(3.2, lambda: app.vars[4].set(100))                            # beyond cap -> clamped to 70 by Scale
step(9.0, lambda: log.append(("after slider move", pct())))
step(9.1, app.on_open)
step(15.0, lambda: log.append(("after OPEN", pct())))
step(15.5, app.on_close)
root.mainloop()
time.sleep(1.0)
log.append(("node armed after window close", b.node_armed()))
for l in log: print(*l)
ex.shutdown(); rclpy.shutdown()
