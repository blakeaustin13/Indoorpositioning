"""
Multi-Crazyflie Lighthouse + OptiTrack Leader/Follower Logger GUI
-----------------------------------------------------------------
Based on the user's single-drone dual logger/control GUI.

Main additions:
- Supports 1, 2, or 3 Crazyflie drones.
- Drone 1 is always the leader.
- Drone 2 and Drone 3 follow Drone 1 with configurable spacing.
- Takeoff positions are separated along the selected formation axis.
- Shape/waypoint/return commands are sent as a formation.
- Supports Lighthouse or Motion Capture navigation.
- Uses one NatNet stream and stores ALL rigid bodies in a dictionary so multiple RB IDs can be tracked at the same time.
- Logs Lighthouse-side data and OptiTrack data independently for each drone.
- Saves per-drone raw CSVs, aligned comparison CSV, Excel summary, and 3D plot.

Important setup:
1. Use different Crazyradio addresses/URIs for each Crazyflie.
2. Give each drone a unique OptiTrack rigid body ID in Motive.
3. Put the drones on the floor 0.5 m apart on the same axis before takeoff.
4. Set Follow Distance to match that spacing.
5. Keep the follow distance at least 0.35 m for Crazyflie 2.x safety.
"""

import csv
import math
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.positioning.position_hl_commander import PositionHlCommander

try:
    import pandas as pd
except Exception:
    pd = None

try:
    import numpy as np
except Exception:
    np = None

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from NatNetClient import NatNetClient
    NATNET_AVAILABLE = True
except Exception:
    NatNetClient = None
    NATNET_AVAILABLE = False


DEFAULT_URIS = [
    "radio://0/80/2M/E7E7E7E7C3",
    "radio://0/90/2M/E7E7E7E7C4",
    "radio://0/100/2M/E7E7E7E7C5",
]

NAV_LIGHTHOUSE = "Lighthouse"
NAV_MOCAP = "Motion Capture"

LIVE_PERIOD_MS = 100
RUN_PERIOD_MS = 10

OT_FRESHNESS_LIMIT_MS = 1000  # allow up to 1 second; Motive RB callbacks prove OptiTrack is alive
EXTPOS_SEND_PERIOD_S = 0.01

MIN_SAFE_FOLLOW_DISTANCE_M = 0.35

# Change these only if OptiTrack axes do not match your Crazyflie room axes
OT_AXIS_ORDER = ("x", "y", "z")
OT_AXIS_SIGN = (1.0, 1.0, 1.0)
OT_OFFSET_M = (0.0, 0.0, 0.0)


@dataclass
class DroneState:
    index: int
    enabled_var: tk.BooleanVar = None
    uri_var: tk.StringVar = None
    rb_id_var: tk.StringVar = None

    scf: SyncCrazyflie = None
    cf: Crazyflie = None
    pc: PositionHlCommander = None

    connected: bool = False
    in_air: bool = False

    live_lh_logconf: LogConfig = None
    run_lh_logconf: LogConfig = None

    live_lh_x: float = None
    live_lh_y: float = None
    live_lh_z: float = None

    live_ot_x: float = None
    live_ot_y: float = None
    live_ot_z: float = None

    ot_latest_pc_time_s: float = None
    ot_latest_frame_id: int = None
    ot_latest_rb_id: int = None
    ot_latest_x: float = None
    ot_latest_y: float = None
    ot_latest_z: float = None
    ot_latest_tracked: bool = False

    # Cached on the GUI thread before starting NatNet.
    # Do not read Tkinter variables from the NatNet callback thread.
    runtime_enabled: bool = False
    runtime_rb_id: int = None

    hover_x: float = 0.0
    hover_y: float = 0.0
    hover_z: float = 0.6

    origin_x: float = 0.0
    origin_y: float = 0.0
    origin_z: float = 0.6

    lh_samples: list = field(default_factory=list)
    ot_samples: list = field(default_factory=list)


class MultiCrazyflieFormationGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Multi-Crazyflie Leader/Follower Lighthouse + OptiTrack GUI")
        self.root.geometry("1520x1020")

        self.drones = [DroneState(i) for i in range(3)]

        self.busy = False
        self.data_lock = threading.Lock()

        self.nav_source_in_use = NAV_LIGHTHOUSE
        self.logging_active = False
        self.current_run_name = None
        self.current_run_size = None
        self.current_shape_center_leader = (0.0, 0.0, 0.6)
        self.run_start_time = None

        self.ot_client = None
        self.ot_connected = False
        self.ot_streaming_ok = False
        self.ot_latest_frame_id = None
        self.last_ot_gui_update_s = 0.0
        self.ot_gui_update_pending = False

        # Multi-rigid-body OptiTrack storage.
        # Key = Motive/NatNet rigid body streaming ID.
        # Value = latest mapped Crazyflie-frame XYZ and timestamp.
        # This fixes the single-RB overwrite problem where only the most
        # recently received rigid body appeared in the GUI.
        self.ot_rigid_bodies = {}
        # IDs that match one of the enabled drones' RB ID boxes.
        self.ot_seen_ids = set()
        # IDs coming from NatNet that are NOT one of the requested drone RB IDs.
        # Motive can stream labeled markers/devices with very large IDs; those
        # are not drone rigid bodies and should not make the GUI look broken.
        self.ot_ignored_seen_ids = set()

        self.extpos_thread = None
        self.extpos_stop_event = threading.Event()
        self.extpos_running = False

        # Keeps low-level position setpoints alive after a streamed smooth circle.
        # Without this, the Crazyflie commander watchdog can see the setpoint stream
        # stop and the drone can drop before the normal commander retakes control.
        self.low_level_hover_thread = None
        self.low_level_hover_stop_event = threading.Event()
        self.low_level_hover_running = False

        self._build_gui()
        cflib.crtp.init_drivers(enable_debug_driver=False)

    # -------------------------------------------------
    # GUI
    # -------------------------------------------------

    def _build_gui(self):
        pad = {"padx": 7, "pady": 5}

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=12, pady=12)

        settings_frame = ttk.LabelFrame(main, text="Formation Settings")
        settings_frame.pack(fill="x", **pad)

        ttk.Label(settings_frame, text="Navigation Source").grid(row=0, column=0, sticky="w", **pad)
        self.nav_source_var = tk.StringVar(value=NAV_LIGHTHOUSE)
        self.nav_source_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.nav_source_var,
            values=[NAV_LIGHTHOUSE, NAV_MOCAP],
            state="readonly",
            width=18,
        )
        self.nav_source_combo.grid(row=0, column=1, sticky="w", **pad)
        self.nav_source_combo.bind("<<ComboboxSelected>>", self._on_nav_source_changed)

        ttk.Label(settings_frame, text="Takeoff Height (m)").grid(row=0, column=2, sticky="w", **pad)
        self.height_var = tk.StringVar(value="0.6")
        ttk.Entry(settings_frame, textvariable=self.height_var, width=10).grid(row=0, column=3, sticky="w", **pad)

        ttk.Label(settings_frame, text="Shape Size (m)").grid(row=0, column=4, sticky="w", **pad)
        self.size_var = tk.StringVar(value="0.6")
        ttk.Entry(settings_frame, textvariable=self.size_var, width=10).grid(row=0, column=5, sticky="w", **pad)

        ttk.Label(settings_frame, text="Flight Speed (m/s)").grid(row=0, column=6, sticky="w", **pad)
        self.speed_var = tk.StringVar(value="0.25")
        ttk.Entry(settings_frame, textvariable=self.speed_var, width=10).grid(row=0, column=7, sticky="w", **pad)

        ttk.Label(settings_frame, text="Leader Shape Center X (m)").grid(row=3, column=0, sticky="w", **pad)
        self.shape_center_x_var = tk.StringVar(value="0.0")
        ttk.Entry(settings_frame, textvariable=self.shape_center_x_var, width=10).grid(row=3, column=1, sticky="w", **pad)

        ttk.Label(settings_frame, text="Leader Shape Center Y (m)").grid(row=3, column=2, sticky="w", **pad)
        self.shape_center_y_var = tk.StringVar(value="0.0")
        ttk.Entry(settings_frame, textvariable=self.shape_center_y_var, width=10).grid(row=3, column=3, sticky="w", **pad)

        ttk.Label(settings_frame, text="Shape Z uses takeoff/hover height").grid(row=3, column=4, columnspan=4, sticky="w", **pad)

        ttk.Label(settings_frame, text="Follow Distance (m)").grid(row=1, column=0, sticky="w", **pad)
        self.follow_distance_var = tk.StringVar(value="0.50")
        ttk.Entry(settings_frame, textvariable=self.follow_distance_var, width=10).grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(settings_frame, text="Formation Axis").grid(row=1, column=2, sticky="w", **pad)
        self.axis_var = tk.StringVar(value="X")
        ttk.Combobox(settings_frame, textvariable=self.axis_var, values=["X", "Y"], state="readonly", width=8).grid(row=1, column=3, sticky="w", **pad)

        self.nav_status_var = tk.StringVar(value="Active nav source: Lighthouse")
        ttk.Label(settings_frame, textvariable=self.nav_status_var).grid(row=1, column=4, columnspan=4, sticky="w", **pad)

        natnet_msg = "NatNetClient.py found" if NATNET_AVAILABLE else "NatNetClient.py NOT found"
        self.natnet_status_var = tk.StringVar(value=natnet_msg)
        ttk.Label(settings_frame, textvariable=self.natnet_status_var).grid(row=2, column=0, columnspan=2, sticky="w", **pad)

        self.ot_status_var = tk.StringVar(value="OptiTrack: not connected")
        ttk.Label(settings_frame, textvariable=self.ot_status_var).grid(row=2, column=2, columnspan=6, sticky="w", **pad)

        drone_frame = ttk.LabelFrame(main, text="Drones - Drone 1 is Leader")
        drone_frame.pack(fill="x", **pad)

        headers = ["Use", "Role", "Crazyflie URI", "OptiTrack RB ID", "Connected", "LH XYZ", "OT XYZ"]
        for c, h in enumerate(headers):
            ttk.Label(drone_frame, text=h).grid(row=0, column=c, sticky="w", **pad)

        self.connected_vars = []
        self.lh_vars = []
        self.ot_vars = []

        for i, drone in enumerate(self.drones):
            drone.enabled_var = tk.BooleanVar(value=(i == 0))
            drone.uri_var = tk.StringVar(value=DEFAULT_URIS[i])
            drone.rb_id_var = tk.StringVar(value=str(i + 1) if i == 0 else "")

            ttk.Checkbutton(drone_frame, variable=drone.enabled_var).grid(row=i + 1, column=0, sticky="w", **pad)
            ttk.Label(drone_frame, text="Leader" if i == 0 else f"Follower {i}").grid(row=i + 1, column=1, sticky="w", **pad)
            ttk.Entry(drone_frame, textvariable=drone.uri_var, width=34).grid(row=i + 1, column=2, sticky="w", **pad)
            ttk.Entry(drone_frame, textvariable=drone.rb_id_var, width=12).grid(row=i + 1, column=3, sticky="w", **pad)

            cv = tk.StringVar(value="No")
            lhv = tk.StringVar(value="nan, nan, nan")
            otv = tk.StringVar(value="nan, nan, nan")
            self.connected_vars.append(cv)
            self.lh_vars.append(lhv)
            self.ot_vars.append(otv)

            ttk.Label(drone_frame, textvariable=cv, width=12).grid(row=i + 1, column=4, sticky="w", **pad)
            ttk.Label(drone_frame, textvariable=lhv, width=22).grid(row=i + 1, column=5, sticky="w", **pad)
            ttk.Label(drone_frame, textvariable=otv, width=22).grid(row=i + 1, column=6, sticky="w", **pad)

        waypoint_frame = ttk.LabelFrame(main, text="Leader Waypoint - Followers keep formation offset")
        waypoint_frame.pack(fill="x", **pad)

        ttk.Label(waypoint_frame, text="Leader X (m)").grid(row=0, column=0, sticky="w", **pad)
        self.wp_x_var = tk.StringVar(value="0.0")
        ttk.Entry(waypoint_frame, textvariable=self.wp_x_var, width=10).grid(row=0, column=1, sticky="w", **pad)

        ttk.Label(waypoint_frame, text="Leader Y (m)").grid(row=0, column=2, sticky="w", **pad)
        self.wp_y_var = tk.StringVar(value="0.0")
        ttk.Entry(waypoint_frame, textvariable=self.wp_y_var, width=10).grid(row=0, column=3, sticky="w", **pad)

        ttk.Label(waypoint_frame, text="Leader Z (m)").grid(row=0, column=4, sticky="w", **pad)
        self.wp_z_var = tk.StringVar(value="0.6")
        ttk.Entry(waypoint_frame, textvariable=self.wp_z_var, width=10).grid(row=0, column=5, sticky="w", **pad)

        ttk.Button(waypoint_frame, text="Go To Formation Waypoint", command=self.goto_waypoint_clicked).grid(row=0, column=6, **pad)
        ttk.Button(waypoint_frame, text="Return Formation To Origin", command=self.return_to_origin_clicked).grid(row=0, column=7, **pad)

        ot_control_frame = ttk.LabelFrame(main, text="OptiTrack Controls")
        ot_control_frame.pack(fill="x", **pad)

        ttk.Button(ot_control_frame, text="Test OptiTrack", command=self.test_optitrack_clicked).grid(row=0, column=0, **pad)
        ttk.Button(ot_control_frame, text="Reconnect OptiTrack", command=self.reconnect_optitrack_clicked).grid(row=0, column=1, **pad)
        ttk.Button(ot_control_frame, text="Stop OptiTrack", command=self.stop_optitrack_clicked).grid(row=0, column=2, **pad)

        control_frame = ttk.LabelFrame(main, text="Flight Controls")
        control_frame.pack(fill="x", **pad)

        ttk.Button(control_frame, text="Connect Enabled Drones", command=self.connect_clicked).grid(row=0, column=0, **pad)
        ttk.Button(control_frame, text="Disconnect Drones", command=self.disconnect_clicked).grid(row=0, column=1, **pad)
        ttk.Button(control_frame, text="Take Off Formation", command=self.takeoff_clicked).grid(row=0, column=2, **pad)
        ttk.Button(control_frame, text="Land Formation", command=self.land_clicked).grid(row=0, column=3, **pad)

        ttk.Button(control_frame, text="Fly Square", command=lambda: self.shape_clicked("square")).grid(row=1, column=0, **pad)
        ttk.Button(control_frame, text="Fly Circle", command=lambda: self.shape_clicked("circle")).grid(row=1, column=1, **pad)
        ttk.Button(control_frame, text="Fly Triangle", command=lambda: self.shape_clicked("triangle")).grid(row=1, column=2, **pad)
        ttk.Button(control_frame, text="EMERGENCY STOP ALL", command=self.emergency_stop_clicked).grid(row=1, column=3, **pad)

        status_frame = ttk.LabelFrame(main, text="Status")
        status_frame.pack(fill="both", expand=True, **pad)

        self.status_text = tk.Text(status_frame, height=24, wrap="word")
        self.status_text.pack(fill="both", expand=True, padx=8, pady=8)

        self._status("Ready. Enable Drone 2/3 only after setting their URI and OptiTrack RB ID.")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _status(self, msg: str):
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}\n"

        def write():
            self.status_text.insert("end", line)
            self.status_text.see("end")

        self.root.after(0, write)

    # -------------------------------------------------
    # Button wrappers
    # -------------------------------------------------

    def connect_clicked(self):
        self._status("Connect enabled drones button pressed.")
        self._run_threaded(self.connect_enabled_drones)

    def disconnect_clicked(self):
        self._status("Disconnect drones button pressed.")
        self._run_threaded(self.disconnect_all_drones)

    def takeoff_clicked(self):
        self._status("Take Off Formation button pressed.")
        self._run_threaded(self.takeoff_formation)

    def land_clicked(self):
        self._status("Land Formation button pressed.")
        self._run_threaded(self.land_formation)

    def emergency_stop_clicked(self):
        self._status("Emergency Stop All button pressed.")
        self._run_threaded(self.emergency_stop_all)

    def goto_waypoint_clicked(self):
        self._status("Formation waypoint button pressed.")
        self._run_threaded(self.goto_formation_waypoint)

    def return_to_origin_clicked(self):
        self._status("Return formation to origin button pressed.")
        self._run_threaded(self.return_formation_to_origin)

    def test_optitrack_clicked(self):
        self._status("Test OptiTrack button pressed.")
        self._run_threaded(self.test_optitrack)

    def reconnect_optitrack_clicked(self):
        self._status("Reconnect OptiTrack button pressed.")
        self._run_threaded(self.reconnect_optitrack)

    def stop_optitrack_clicked(self):
        self._status("Stop OptiTrack button pressed.")
        self._run_threaded(self.stop_optitrack_manual)

    def shape_clicked(self, shape_name: str):
        self._status(f"{shape_name.capitalize()} button pressed.")
        self._run_threaded(lambda: self.fly_shape_formation(shape_name))

    def _run_threaded(self, target):
        if self.busy:
            self._status("Busy. Wait for the current action to finish.")
            return

        def worker():
            try:
                target()
            except Exception as e:
                tb = traceback.format_exc()
                print(tb)
                self._status(f"ERROR: {e}")
            finally:
                self.root.after(0, self._update_live_labels)
                self.root.after(0, self._update_ready_status)

        threading.Thread(target=worker, daemon=True).start()

    # -------------------------------------------------
    # Utility
    # -------------------------------------------------

    def enabled_drones(self):
        return [d for d in self.drones if d.enabled_var.get()]

    def connected_drones(self):
        return [d for d in self.enabled_drones() if d.connected and d.cf is not None]

    def _safe_float(self, var: tk.StringVar, name: str, minimum: float = None) -> float:
        try:
            value = float(var.get())
        except ValueError:
            raise ValueError(f"{name} must be a number.")
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
        return value

    def _safe_int_text(self, text: str, name: str):
        text = text.strip()
        if text == "":
            return None
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"{name} must be a whole-number OptiTrack rigid body ID.")


    def _refresh_runtime_drone_settings(self):
        """Copy GUI values into plain Python fields before NatNet callbacks use them.

        Tkinter variables must only be read on the GUI/main thread. Reading
        enabled_var or rb_id_var inside the NatNet callback can freeze Tkinter.
        """
        for d in self.drones:
            d.runtime_enabled = bool(d.enabled_var.get())
            d.runtime_rb_id = self._safe_int_text(d.rb_id_var.get(), f"Drone {d.index + 1} RB ID")

    def _format_filename_number(self, value: float) -> str:
        return f"{value:.2f}".replace(".", "p")

    def _sanitize_filename_part(self, text: str) -> str:
        return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in text)

    def _selected_nav_source(self):
        return self.nav_source_var.get().strip() or NAV_LIGHTHOUSE

    def _follow_distance(self):
        dist = self._safe_float(self.follow_distance_var, "Follow Distance", minimum=MIN_SAFE_FOLLOW_DISTANCE_M)
        return dist

    def _formation_offset_for_drone(self, drone_index: int):
        """Leader offset is 0. Follower 1 is -dist on selected axis, follower 2 is -2*dist."""
        dist = self._follow_distance()
        axis = self.axis_var.get().strip().upper()
        k = drone_index
        if axis == "Y":
            return 0.0, -k * dist, 0.0
        return -k * dist, 0.0, 0.0

    def _target_for_drone_from_leader_target(self, drone: DroneState, leader_target):
        lx, ly, lz = leader_target
        ox, oy, oz = self._formation_offset_for_drone(drone.index)
        return lx + ox, ly + oy, lz + oz

    def _leader_shape_center(self, z: float):
        """Leader shape center from GUI input. Z stays at current flight/hover height."""
        cx = self._safe_float(self.shape_center_x_var, "Leader Shape Center X")
        cy = self._safe_float(self.shape_center_y_var, "Leader Shape Center Y")
        return (cx, cy, z)

    def _shape_center_for_drone(self, drone: DroneState, leader_center):
        return self._target_for_drone_from_leader_target(drone, leader_center)

    def _map_optitrack_xyz(self, x, y, z):
        raw = {"x": x, "y": y, "z": z}
        ox = OT_AXIS_SIGN[0] * raw[OT_AXIS_ORDER[0]] + OT_OFFSET_M[0]
        oy = OT_AXIS_SIGN[1] * raw[OT_AXIS_ORDER[1]] + OT_OFFSET_M[1]
        oz = OT_AXIS_SIGN[2] * raw[OT_AXIS_ORDER[2]] + OT_OFFSET_M[2]
        return ox, oy, oz

    def _update_ready_status(self):
        if not NATNET_AVAILABLE:
            self.ot_status_var.set("OptiTrack: NatNetClient.py missing")
        elif not self.ot_connected:
            self.ot_status_var.set("OptiTrack: not connected")
        elif not self.ot_streaming_ok and not any(d.ot_latest_pc_time_s is not None for d in self.drones):
            self.ot_status_var.set("OptiTrack: connected, waiting for rigid body data")
        else:
            seen = []
            missing = []
            with self.data_lock:
                for d in self.enabled_drones():
                    rid = self._safe_int_text(d.rb_id_var.get(), f"Drone {d.index + 1} RB ID")
                    if rid is None:
                        missing.append(f"D{d.index + 1}: no RB ID")
                    elif d.ot_latest_pc_time_s is not None:
                        seen.append(f"D{d.index + 1}")
                    else:
                        missing.append(f"D{d.index + 1}: RB {rid} not seen")
            if missing:
                with self.data_lock:
                    seen_ids_txt = ", ".join(str(x) for x in sorted(self.ot_seen_ids)) or "none"
                    ignored_count = len(self.ot_ignored_seen_ids)
                    ignored_note = f" | ignored non-drone NatNet IDs: {ignored_count}" if ignored_count else ""
                self.ot_status_var.set("OptiTrack: streaming | " + "; ".join(missing) + f" | seen requested RB IDs: {seen_ids_txt}" + ignored_note)
            else:
                self.ot_status_var.set("OptiTrack: ready for " + ", ".join(seen))

        self.nav_status_var.set(f"Active nav source: {self.nav_source_in_use if any(d.in_air for d in self.drones) else self._selected_nav_source()}")

        for i, d in enumerate(self.drones):
            self.connected_vars[i].set("Yes" if d.connected else "No")

    def _update_live_labels(self):
        with self.data_lock:
            for i, d in enumerate(self.drones):
                self.lh_vars[i].set(self._fmt_xyz(d.live_lh_x, d.live_lh_y, d.live_lh_z))
                self.ot_vars[i].set(self._fmt_xyz(d.live_ot_x, d.live_ot_y, d.live_ot_z))

    def _fmt_xyz(self, x, y, z):
        if x is None or y is None or z is None:
            return "nan, nan, nan"
        return f"{x:.3f}, {y:.3f}, {z:.3f}"

    def _on_nav_source_changed(self, event=None):
        selected = self._selected_nav_source()
        if any(d.in_air for d in self.drones):
            self._status(f"Navigation source changed to '{selected}'. It will apply after landing and next takeoff.")
        else:
            self._status(f"Navigation source set to '{selected}'. Restarting live logs.")
            for d in self.connected_drones():
                self.restart_live_logging_for_drone(d)
        self._update_ready_status()

    # -------------------------------------------------
    # OptiTrack
    # -------------------------------------------------

    def test_optitrack(self):
        self.busy = True
        try:
            self._status("Testing OptiTrack ...")
            self._start_optitrack_client()

            timeout_s = 3.0
            t0 = time.time()
            while time.time() - t0 < timeout_s:
                if self._all_enabled_rb_seen(require_fresh=False):
                    break
                time.sleep(0.1)

            if self._all_enabled_rb_seen(require_fresh=False):
                self._status("OptiTrack test passed for all enabled drone RB IDs.")
            else:
                self._status("OptiTrack is running, but at least one enabled drone RB ID has not been seen.")
            self._update_ready_status()
        finally:
            self.busy = False

    def reconnect_optitrack(self):
        self.busy = True
        try:
            self._status("Reconnecting OptiTrack ...")
            self._stop_optitrack_client()
            time.sleep(0.5)
            self._start_optitrack_client()
            self._status("Reconnect finished.")
        finally:
            self.busy = False

    def stop_optitrack_manual(self):
        self.busy = True
        try:
            self._stop_optitrack_client()
            self._status("OptiTrack stopped.")
        finally:
            self.busy = False

    def _start_optitrack_client(self):
        self._refresh_runtime_drone_settings()

        if not NATNET_AVAILABLE:
            self._status("NatNetClient.py not found.")
            self.ot_connected = False
            self.ot_streaming_ok = False
            return

        self._stop_optitrack_client()

        self.ot_client = NatNetClient(server_ip="127.0.0.1")
        self.ot_client.newFrameListener = self._ot_new_frame_callback
        self.ot_client.rigidBodyListener = self._ot_rigid_body_callback

        ok = self.ot_client.run()
        if ok is False:
            self._status("OptiTrack client failed to start.")
            self.ot_connected = False
            return

        with self.data_lock:
            self.ot_connected = True
            self.ot_streaming_ok = False
            self.ot_latest_frame_id = None
            self.ot_rigid_bodies.clear()
            self.ot_seen_ids.clear()
            self.ot_ignored_seen_ids.clear()
            for d in self.drones:
                # runtime_enabled/runtime_rb_id are intentionally kept from GUI snapshot.
                d.ot_latest_pc_time_s = None
                d.ot_latest_frame_id = None
                d.ot_latest_rb_id = None
                d.ot_latest_x = None
                d.ot_latest_y = None
                d.ot_latest_z = None
                d.ot_latest_tracked = False
                d.live_ot_x = None
                d.live_ot_y = None
                d.live_ot_z = None

        self._status("OptiTrack client started.")
        self.root.after(0, self._update_live_labels)
        self.root.after(0, self._update_ready_status)

    def _stop_optitrack_client(self):
        try:
            if self.ot_client is not None:
                try:
                    self.ot_client.shutdown()
                except Exception:
                    pass
                self.ot_client = None
        finally:
            with self.data_lock:
                self.ot_connected = False
                self.ot_streaming_ok = False
                self.ot_latest_frame_id = None
                self.ot_rigid_bodies.clear()
                self.ot_seen_ids.clear()
                self.ot_ignored_seen_ids.clear()
                for d in self.drones:
                    d.ot_latest_pc_time_s = None
                    d.ot_latest_frame_id = None
                    d.ot_latest_rb_id = None
                    d.ot_latest_x = None
                    d.ot_latest_y = None
                    d.ot_latest_z = None
                    d.ot_latest_tracked = False
                    d.live_ot_x = None
                    d.live_ot_y = None
                    d.live_ot_z = None
            self.root.after(0, self._update_live_labels)

    def _request_ot_gui_update(self, force=False):
        """Throttle GUI updates from the NatNet thread.

        Only one Tkinter callback is allowed to be pending at a time. This prevents
        the NatNet receive thread from flooding Tkinter with thousands of queued
        GUI updates, which is what causes Windows to show Not Responding.
        """
        now = time.perf_counter()
        if not force and (now - self.last_ot_gui_update_s) < 0.25:
            return
        if self.ot_gui_update_pending:
            return
        self.last_ot_gui_update_s = now
        self.ot_gui_update_pending = True

        def do_update():
            try:
                self._update_live_labels()
                self._update_ready_status()
            finally:
                self.ot_gui_update_pending = False

        try:
            self.root.after(0, do_update)
        except Exception:
            self.ot_gui_update_pending = False

    def _ot_new_frame_callback(self, frame_number):
        with self.data_lock:
            self.ot_streaming_ok = True
            self.ot_latest_frame_id = frame_number
        self._request_ot_gui_update(force=False)

    def _ot_rigid_body_callback(self, rigid_body_id, position, rotation):
        """NatNet rigid-body callback.

        This version is intentionally written for MULTIPLE rigid bodies.
        The old single-drone style only kept one latest_rb_id/latest_x/latest_y/latest_z,
        so the last rigid body in the NatNet packet could overwrite the first one.
        Here every rigid body is stored by its streaming ID in self.ot_rigid_bodies.
        """
        try:
            rid = int(rigid_body_id)

            # IMPORTANT FIX:
            # Some NatNetClient.py versions call this same listener for extra
            # Motive stream objects, especially labeled markers/devices. Those
            # IDs are often huge numbers such as 9575xxxxx. They are NOT drone
            # rigid-body streaming IDs. Only accept IDs that are currently typed
            # into the enabled drone RB ID boxes. This prevents one drone or a
            # marker from overwriting/confusing the multi-drone lookup.
            with self.data_lock:
                expected_ids = {d.runtime_rb_id for d in self.drones if d.runtime_enabled and d.runtime_rb_id is not None}

            if expected_ids and rid not in expected_ids:
                with self.data_lock:
                    self.ot_connected = True
                    self.ot_streaming_ok = True
                    if len(self.ot_ignored_seen_ids) < 50:
                        self.ot_ignored_seen_ids.add(rid)
                self._request_ot_gui_update(force=False)
                return

            x = float(position[0])
            y = float(position[1])
            z = float(position[2])
            x_cf, y_cf, z_cf = self._map_optitrack_xyz(x, y, z)
            now_pc_time_s = time.perf_counter()

            with self.data_lock:
                self.ot_connected = True
                self.ot_streaming_ok = True
                self.ot_seen_ids.add(rid)
                self.ot_rigid_bodies[rid] = {
                    "pc_time_s": now_pc_time_s,
                    "frame_id": self.ot_latest_frame_id,
                    "x_m": x_cf,
                    "y_m": y_cf,
                    "z_m": z_cf,
                    "tracked": True,
                }

                # Copy the correct dictionary entry into the matching enabled drone.
                for d in self.drones:
                    if not d.runtime_enabled or d.runtime_rb_id != rid:
                        continue
                    rb = self.ot_rigid_bodies[rid]
                    d.ot_latest_pc_time_s = rb["pc_time_s"]
                    d.ot_latest_frame_id = rb["frame_id"]
                    d.ot_latest_rb_id = rid
                    d.ot_latest_x = rb["x_m"]
                    d.ot_latest_y = rb["y_m"]
                    d.ot_latest_z = rb["z_m"]
                    d.ot_latest_tracked = True

                    d.live_ot_x = rb["x_m"]
                    d.live_ot_y = rb["y_m"]
                    d.live_ot_z = rb["z_m"]

                    if self.logging_active:
                        d.ot_samples.append({
                            "pc_time_s": rb["pc_time_s"],
                            "rb_id": rid,
                            "x_m": rb["x_m"],
                            "y_m": rb["y_m"],
                            "z_m": rb["z_m"],
                            "tracked_flag": 1,
                        })

            self._request_ot_gui_update(force=False)
        except Exception:
            pass

    def _wait_for_fresh_optitrack_for_drone(self, drone: DroneState, timeout_s=2.0):
        self._refresh_runtime_drone_settings()
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with self.data_lock:
                rid = drone.runtime_rb_id
                rb = self.ot_rigid_bodies.get(rid) if rid is not None else None
                ot_pc_time_s = None if rb is None else rb["pc_time_s"]
            if ot_pc_time_s is not None:
                age_ms = (time.perf_counter() - ot_pc_time_s) * 1000.0
                if age_ms <= OT_FRESHNESS_LIMIT_MS:
                    return True
            time.sleep(0.02)
        return False

    def _all_enabled_rb_seen(self, require_fresh=True):
        # Refresh GUI selections on the main/test thread before checking.
        # Do not do this inside the NatNet callback.
        self._refresh_runtime_drone_settings()
        now = time.perf_counter()
        with self.data_lock:
            for d in self.enabled_drones():
                rid = d.runtime_rb_id
                if rid is None:
                    return False
                rb = self.ot_rigid_bodies.get(rid)
                if rb is None:
                    return False
                if require_fresh:
                    age_ms = (now - rb["pc_time_s"]) * 1000.0
                    if age_ms > OT_FRESHNESS_LIMIT_MS:
                        return False
            return True

    # -------------------------------------------------
    # External position feed
    # -------------------------------------------------

    def start_extpos_feed(self):
        if self.extpos_running:
            return
        self.extpos_stop_event.clear()
        self.extpos_thread = threading.Thread(target=self._extpos_worker, daemon=True)
        self.extpos_thread.start()
        self.extpos_running = True
        self._status("Motion capture external-position feed started for enabled drones.")

    def stop_extpos_feed(self):
        if not self.extpos_running:
            return
        self.extpos_stop_event.set()
        if self.extpos_thread is not None and self.extpos_thread.is_alive():
            self.extpos_thread.join(timeout=1.0)
        self.extpos_thread = None
        self.extpos_running = False
        self._status("Motion capture external-position feed stopped.")

    def _extpos_worker(self):
        while not self.extpos_stop_event.is_set():
            try:
                if self.nav_source_in_use == NAV_MOCAP:
                    for d in self.connected_drones():
                        with self.data_lock:
                            ot_pc_time_s = d.ot_latest_pc_time_s
                            ot_x = d.ot_latest_x
                            ot_y = d.ot_latest_y
                            ot_z = d.ot_latest_z
                            ot_tracked = d.ot_latest_tracked

                        if ot_pc_time_s is not None and ot_tracked:
                            age_ms = (time.perf_counter() - ot_pc_time_s) * 1000.0
                            if age_ms <= OT_FRESHNESS_LIMIT_MS and ot_x is not None:
                                d.cf.extpos.send_extpos(ot_x, ot_y, ot_z)
            except Exception:
                pass
            time.sleep(EXTPOS_SEND_PERIOD_S)

    # -------------------------------------------------
    # Crazyflie connection and setup
    # -------------------------------------------------

    def connect_enabled_drones(self):
        self.busy = True
        try:
            selected = self._selected_nav_source()
            self.nav_source_in_use = selected

            if not self.enabled_drones():
                self._status("No drones are enabled.")
                return

            uri_set = set()
            for d in self.enabled_drones():
                uri = d.uri_var.get().strip()
                if not uri:
                    self._status(f"Drone {d.index + 1} has no URI.")
                    return
                if uri in uri_set:
                    self._status("Each enabled drone must use a different Crazyflie URI.")
                    return
                uri_set.add(uri)

            if selected == NAV_MOCAP:
                rb_set = set()
                for d in self.enabled_drones():
                    rid = self._safe_int_text(d.rb_id_var.get(), f"Drone {d.index + 1} RB ID")
                    if rid is None:
                        self._status(f"Drone {d.index + 1} needs an OptiTrack RB ID for Motion Capture navigation.")
                        return
                    if rid in rb_set:
                        self._status("Each enabled drone must use a different OptiTrack RB ID.")
                        return
                    rb_set.add(rid)

            for d in self.enabled_drones():
                if d.connected:
                    continue
                uri = d.uri_var.get().strip()
                self._status(f"Connecting Drone {d.index + 1} to {uri} ...")
                d.scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache=f"./cache_d{d.index + 1}"))
                d.scf.open_link()
                d.cf = d.scf.cf
                time.sleep(0.5)

                try:
                    d.cf.platform.send_arming_request(True)
                    time.sleep(0.5)
                except Exception as e:
                    self._status(f"Drone {d.index + 1}: arming request skipped: {e}")

                try:
                    d.cf.param.set_value("stabilizer.estimator", "2")
                    time.sleep(0.2)
                except Exception as e:
                    self._status(f"Drone {d.index + 1}: could not set stabilizer.estimator=2: {e}")

                self._set_nav_params_for_drone(d, selected)
                self.reset_estimator_for_drone(d)
                self.start_live_logging_for_drone(d)

                d.connected = True
                self._status(f"Drone {d.index + 1} connected successfully.")

            self._update_ready_status()
        finally:
            self.busy = False

    def disconnect_all_drones(self):
        self.busy = True
        try:
            if self.logging_active:
                self.stop_run_logging()

            self.stop_extpos_feed()

            if any(d.in_air for d in self.drones):
                self._status("At least one drone is in the air. Land before disconnecting.")
                return

            for d in self.drones:
                self.stop_live_logging_for_drone(d)
                if d.scf is not None:
                    try:
                        d.scf.close_link()
                    except Exception:
                        pass
                d.scf = None
                d.cf = None
                d.pc = None
                d.connected = False
                self._status(f"Drone {d.index + 1} disconnected.")

            self._update_ready_status()
        finally:
            self.busy = False

    def _set_nav_params_for_drone(self, drone: DroneState, selected_nav: str):
        if not drone.cf:
            return
        try:
            if selected_nav == NAV_LIGHTHOUSE:
                drone.cf.param.set_value("lighthouse.method", "1")
                self._status(f"Drone {drone.index + 1}: set lighthouse.method = 1 for Lighthouse navigation.")
            else:
                drone.cf.param.set_value("lighthouse.method", "0")
                self._status(f"Drone {drone.index + 1}: set lighthouse.method = 0 for raw Lighthouse collection/MoCap nav.")
            time.sleep(0.2)
        except Exception as e:
            self._status(f"Drone {drone.index + 1}: could not set lighthouse.method: {e}")

    def reset_estimator_for_drone(self, drone: DroneState):
        if not drone.cf:
            return
        self._status(f"Drone {drone.index + 1}: resetting Kalman estimator...")
        try:
            drone.cf.param.set_value("kalman.resetEstimation", "1")
            time.sleep(0.1)
            drone.cf.param.set_value("kalman.resetEstimation", "0")
            time.sleep(1.5)
            self._status(f"Drone {drone.index + 1}: estimator reset complete.")
        except Exception as e:
            self._status(f"Drone {drone.index + 1}: estimator reset failed: {e}")

    # -------------------------------------------------
    # Live logging
    # -------------------------------------------------

    def restart_live_logging_for_drone(self, drone: DroneState):
        self.stop_live_logging_for_drone(drone)
        self.start_live_logging_for_drone(drone)

    def start_live_logging_for_drone(self, drone: DroneState):
        if not drone.cf:
            return
        selected_nav = self._selected_nav_source()

        try:
            logconf = LogConfig(name=f"LiveLHDisplay_D{drone.index + 1}", period_in_ms=LIVE_PERIOD_MS)
            if selected_nav == NAV_LIGHTHOUSE:
                logconf.add_variable("stateEstimate.x", "float")
                logconf.add_variable("stateEstimate.y", "float")
                logconf.add_variable("stateEstimate.z", "float")

                def cb(timestamp, data, logconf, drone=drone):
                    self._live_lh_est_callback(drone, timestamp, data, logconf)

                logconf.data_received_cb.add_callback(cb)
            else:
                logconf.add_variable("lighthouse.x", "float")
                logconf.add_variable("lighthouse.y", "float")
                logconf.add_variable("lighthouse.z", "float")
                logconf.add_variable("lighthouse.status", "uint8_t")
                logconf.add_variable("lighthouse.bsActive", "uint16_t")

                def cb(timestamp, data, logconf, drone=drone):
                    self._live_lh_raw_callback(drone, timestamp, data, logconf)

                logconf.data_received_cb.add_callback(cb)

            drone.cf.log.add_config(logconf)
            logconf.start()
            drone.live_lh_logconf = logconf
            self._status(f"Drone {drone.index + 1}: live Lighthouse display started.")
        except Exception as e:
            drone.live_lh_logconf = None
            self._status(f"Drone {drone.index + 1}: could not start live Lighthouse display: {e}")

    def stop_live_logging_for_drone(self, drone: DroneState):
        try:
            if drone.live_lh_logconf is not None and drone.cf is not None:
                try:
                    drone.live_lh_logconf.stop()
                except Exception:
                    pass
                try:
                    drone.cf.log.delete_config(drone.live_lh_logconf)
                except Exception:
                    pass
        finally:
            drone.live_lh_logconf = None

    def _live_lh_est_callback(self, drone: DroneState, timestamp, data, logconf):
        with self.data_lock:
            drone.live_lh_x = float(data["stateEstimate.x"])
            drone.live_lh_y = float(data["stateEstimate.y"])
            drone.live_lh_z = float(data["stateEstimate.z"])
        self.root.after(0, self._update_live_labels)

    def _live_lh_raw_callback(self, drone: DroneState, timestamp, data, logconf):
        with self.data_lock:
            drone.live_lh_x = float(data["lighthouse.x"])
            drone.live_lh_y = float(data["lighthouse.y"])
            drone.live_lh_z = float(data["lighthouse.z"])
        self.root.after(0, self._update_live_labels)

    # -------------------------------------------------
    # Run logging
    # -------------------------------------------------

    def start_run_logging(self, run_name: str, run_size: float):
        self.current_run_name = run_name
        self.current_run_size = run_size
        self.run_start_time = time.time()
        self.logging_active = False

        for d in self.connected_drones():
            d.lh_samples = []
            d.ot_samples = []

            try:
                logconf = LogConfig(name=f"RunLH_D{d.index + 1}", period_in_ms=RUN_PERIOD_MS)
                if self.nav_source_in_use == NAV_LIGHTHOUSE:
                    logconf.add_variable("stateEstimate.x", "float")
                    logconf.add_variable("stateEstimate.y", "float")
                    logconf.add_variable("stateEstimate.z", "float")

                    def cb(timestamp, data, logconf, drone=d):
                        self._run_lh_est_callback(drone, timestamp, data, logconf)

                    logconf.data_received_cb.add_callback(cb)
                else:
                    logconf.add_variable("lighthouse.x", "float")
                    logconf.add_variable("lighthouse.y", "float")
                    logconf.add_variable("lighthouse.z", "float")
                    logconf.add_variable("lighthouse.status", "uint8_t")
                    logconf.add_variable("lighthouse.bsActive", "uint16_t")

                    def cb(timestamp, data, logconf, drone=d):
                        self._run_lh_raw_callback(drone, timestamp, data, logconf)

                    logconf.data_received_cb.add_callback(cb)

                d.cf.log.add_config(logconf)
                logconf.start()
                d.run_lh_logconf = logconf
            except Exception as e:
                self._status(f"Drone {d.index + 1}: could not start run logger: {e}")

        self.logging_active = True
        self._status(f"Started independent logging for {run_name} using {self.nav_source_in_use} navigation.")

    def _run_lh_est_callback(self, drone: DroneState, timestamp, data, logconf):
        if not self.logging_active:
            return
        now_s = time.perf_counter()
        with self.data_lock:
            drone.lh_samples.append({
                "pc_time_s": now_s,
                "source_label": "lh_nav_est",
                "x_m": float(data["stateEstimate.x"]),
                "y_m": float(data["stateEstimate.y"]),
                "z_m": float(data["stateEstimate.z"]),
                "status": "",
                "bs_active": "",
            })

    def _run_lh_raw_callback(self, drone: DroneState, timestamp, data, logconf):
        if not self.logging_active:
            return
        now_s = time.perf_counter()
        with self.data_lock:
            drone.lh_samples.append({
                "pc_time_s": now_s,
                "source_label": "lh_raw",
                "x_m": float(data["lighthouse.x"]),
                "y_m": float(data["lighthouse.y"]),
                "z_m": float(data["lighthouse.z"]),
                "status": int(data["lighthouse.status"]),
                "bs_active": int(data["lighthouse.bsActive"]),
            })

    def stop_run_logging(self):
        run_time_s = 0.0
        if self.run_start_time is not None:
            run_time_s = time.time() - self.run_start_time

        for d in self.drones:
            try:
                if d.run_lh_logconf is not None and d.cf is not None:
                    try:
                        d.run_lh_logconf.stop()
                    except Exception:
                        pass
                    try:
                        d.cf.log.delete_config(d.run_lh_logconf)
                    except Exception:
                        pass
            finally:
                d.run_lh_logconf = None

        self.logging_active = False
        self._save_run_files(run_time_s)

    def _interp_series(self, target_t, src_t, src_v):
        if np is None:
            return None
        if len(src_t) < 2 or len(src_v) < 2:
            return None
        return np.interp(target_t, src_t, src_v)

    def _build_aligned_dataframe_for_drone(self, drone: DroneState):
        if np is None or pd is None:
            return None
        if len(drone.lh_samples) < 2 or len(drone.ot_samples) < 2:
            return None

        lh_df = pd.DataFrame(drone.lh_samples).sort_values("pc_time_s").reset_index(drop=True)
        ot_df = pd.DataFrame(drone.ot_samples).sort_values("pc_time_s").reset_index(drop=True)

        lh_t = lh_df["pc_time_s"].to_numpy(dtype=float)
        ot_t = ot_df["pc_time_s"].to_numpy(dtype=float)

        t_start = max(lh_t[0], ot_t[0])
        t_end = min(lh_t[-1], ot_t[-1])
        if t_end <= t_start:
            return None

        dt = 0.01
        target_t = np.arange(t_start, t_end + 1e-9, dt)
        if len(target_t) < 2:
            return None

        lh_x = self._interp_series(target_t, lh_t, lh_df["x_m"].to_numpy(dtype=float))
        lh_y = self._interp_series(target_t, lh_t, lh_df["y_m"].to_numpy(dtype=float))
        lh_z = self._interp_series(target_t, lh_t, lh_df["z_m"].to_numpy(dtype=float))
        ot_x = self._interp_series(target_t, ot_t, ot_df["x_m"].to_numpy(dtype=float))
        ot_y = self._interp_series(target_t, ot_t, ot_df["y_m"].to_numpy(dtype=float))
        ot_z = self._interp_series(target_t, ot_t, ot_df["z_m"].to_numpy(dtype=float))

        if any(v is None for v in [lh_x, lh_y, lh_z, ot_x, ot_y, ot_z]):
            return None

        err_x = lh_x - ot_x
        err_y = lh_y - ot_y
        err_z = lh_z - ot_z
        err_3d = np.sqrt(err_x**2 + err_y**2 + err_z**2)

        return pd.DataFrame({
            "pc_time_s": target_t,
            "lh_x_m": lh_x,
            "lh_y_m": lh_y,
            "lh_z_m": lh_z,
            "ot_x_m": ot_x,
            "ot_y_m": ot_y,
            "ot_z_m": ot_z,
            "error_x_m": err_x,
            "error_y_m": err_y,
            "error_z_m": err_z,
            "error_3d_m": err_3d,
        })

    def _save_run_files(self, run_time_s):
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        os.makedirs(desktop, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = self._sanitize_filename_part(self.current_run_name or "run")
        run_size = self.current_run_size if self.current_run_size is not None else 0.0
        size_str = self._format_filename_number(run_size)
        time_str = self._format_filename_number(run_time_s)
        nav_str = "OptiTrack" if self.nav_source_in_use == NAV_MOCAP else "Lighthouse"

        base_name = f"formation_{run_name}_using_{nav_str}_size{size_str}m_time{time_str}s_{timestamp}"
        folder = os.path.join(desktop, base_name)
        os.makedirs(folder, exist_ok=True)

        summary_rows = [
            ["navigation_source_used", self.nav_source_in_use],
            ["run_name", self.current_run_name],
            ["shape_size_m", run_size],
            ["run_time_s", round(run_time_s, 3)],
            ["leader_shape_center_x_m", round(self.current_shape_center_leader[0], 6)],
            ["leader_shape_center_y_m", round(self.current_shape_center_leader[1], 6)],
            ["leader_shape_center_z_m", round(self.current_shape_center_leader[2], 6)],
            ["follow_distance_m", self.follow_distance_var.get()],
            ["formation_axis", self.axis_var.get()],
            ["saved_at", timestamp],
        ]

        excel_path = os.path.join(folder, base_name + "_summary.xlsx")

        writer = None
        if pd is not None:
            try:
                writer = pd.ExcelWriter(excel_path, engine="openpyxl")
            except Exception as e:
                self._status(f"Could not open Excel writer: {e}")
                writer = None

        for d in self.connected_drones():
            label = f"drone{d.index + 1}"
            lh_csv = os.path.join(folder, f"{base_name}_{label}_lighthouse_raw.csv")
            ot_csv = os.path.join(folder, f"{base_name}_{label}_optitrack_raw.csv")
            aligned_csv = os.path.join(folder, f"{base_name}_{label}_aligned_comparison.csv")
            png_path = os.path.join(folder, f"{base_name}_{label}_3d_path.png")

            lh_columns = ["pc_time_s", "source_label", "x_m", "y_m", "z_m", "status", "bs_active"]
            with open(lh_csv, "w", newline="") as f:
                writer_csv = csv.DictWriter(f, fieldnames=lh_columns)
                writer_csv.writeheader()
                writer_csv.writerows(d.lh_samples)

            ot_columns = ["pc_time_s", "rb_id", "x_m", "y_m", "z_m", "tracked_flag"]
            with open(ot_csv, "w", newline="") as f:
                writer_csv = csv.DictWriter(f, fieldnames=ot_columns)
                writer_csv.writeheader()
                writer_csv.writerows(d.ot_samples)

            self._status(f"Saved Drone {d.index + 1} Lighthouse raw CSV: {lh_csv}")
            self._status(f"Saved Drone {d.index + 1} OptiTrack raw CSV: {ot_csv}")

            aligned_df = self._build_aligned_dataframe_for_drone(d)
            mean_3d = rmse_3d = max_3d = None
            if aligned_df is not None:
                aligned_df.to_csv(aligned_csv, index=False)
                mean_3d = float(aligned_df["error_3d_m"].mean())
                rmse_3d = float(np.sqrt((aligned_df["error_3d_m"] ** 2).mean()))
                max_3d = float(aligned_df["error_3d_m"].max())
                self._status(f"Saved Drone {d.index + 1} aligned comparison CSV: {aligned_csv}")

            ideal_csv = os.path.join(folder, f"{base_name}_{label}_ideal_shape_error.csv")
            ideal_png = os.path.join(folder, f"{base_name}_{label}_ideal_overlay_2d.png")
            ideal_df = self._build_ideal_error_dataframe_for_drone(d)
            ideal_mean_2d = ideal_rmse_2d = ideal_max_2d = None
            ideal_mean_3d = ideal_rmse_3d = ideal_max_3d = None
            if ideal_df is not None and len(ideal_df) > 0:
                ideal_df.to_csv(ideal_csv, index=False)
                ideal_mean_2d = float(ideal_df["ideal_error_2d_m"].mean())
                ideal_rmse_2d = float(np.sqrt((ideal_df["ideal_error_2d_m"] ** 2).mean()))
                ideal_max_2d = float(ideal_df["ideal_error_2d_m"].max())
                ideal_mean_3d = float(ideal_df["ideal_error_3d_m"].mean())
                ideal_rmse_3d = float(np.sqrt((ideal_df["ideal_error_3d_m"] ** 2).mean()))
                ideal_max_3d = float(ideal_df["ideal_error_3d_m"].max())
                self._status(
                    f"Drone {d.index + 1} ideal-shape error: "
                    f"2D mean={ideal_mean_2d:.4f} m, 2D RMSE={ideal_rmse_2d:.4f} m, 2D max={ideal_max_2d:.4f} m"
                )
                try:
                    self._save_ideal_overlay_plot_for_drone(d, ideal_df, ideal_png)
                except Exception as e:
                    self._status(f"Could not save Drone {d.index + 1} ideal overlay plot: {e}")

            summary_rows.extend([
                [f"drone{d.index + 1}_uri", d.uri_var.get().strip()],
                [f"drone{d.index + 1}_rb_id", d.rb_id_var.get().strip()],
                [f"drone{d.index + 1}_ideal_center_x_m", round(self._shape_center_for_drone(d, self.current_shape_center_leader)[0], 6)],
                [f"drone{d.index + 1}_ideal_center_y_m", round(self._shape_center_for_drone(d, self.current_shape_center_leader)[1], 6)],
                [f"drone{d.index + 1}_ideal_center_z_m", round(self._shape_center_for_drone(d, self.current_shape_center_leader)[2], 6)],
                [f"drone{d.index + 1}_lh_sample_count", len(d.lh_samples)],
                [f"drone{d.index + 1}_ot_sample_count", len(d.ot_samples)],
                [f"drone{d.index + 1}_mean_3d_error_m", "" if mean_3d is None else round(mean_3d, 6)],
                [f"drone{d.index + 1}_rmse_3d_error_m", "" if rmse_3d is None else round(rmse_3d, 6)],
                [f"drone{d.index + 1}_max_3d_error_m", "" if max_3d is None else round(max_3d, 6)],
                [f"drone{d.index + 1}_ideal_mean_2d_error_m", "" if ideal_mean_2d is None else round(ideal_mean_2d, 6)],
                [f"drone{d.index + 1}_ideal_rmse_2d_error_m", "" if ideal_rmse_2d is None else round(ideal_rmse_2d, 6)],
                [f"drone{d.index + 1}_ideal_max_2d_error_m", "" if ideal_max_2d is None else round(ideal_max_2d, 6)],
                [f"drone{d.index + 1}_ideal_mean_3d_error_m", "" if ideal_mean_3d is None else round(ideal_mean_3d, 6)],
                [f"drone{d.index + 1}_ideal_rmse_3d_error_m", "" if ideal_rmse_3d is None else round(ideal_rmse_3d, 6)],
                [f"drone{d.index + 1}_ideal_max_3d_error_m", "" if ideal_max_3d is None else round(ideal_max_3d, 6)],
            ])

            if pd is not None and writer is not None:
                try:
                    pd.DataFrame(d.lh_samples).to_excel(writer, index=False, sheet_name=f"D{d.index + 1}_LHRaw")
                    pd.DataFrame(d.ot_samples).to_excel(writer, index=False, sheet_name=f"D{d.index + 1}_OTRaw")
                    if aligned_df is not None:
                        aligned_df.to_excel(writer, index=False, sheet_name=f"D{d.index + 1}_Aligned")
                    if ideal_df is not None:
                        ideal_df.to_excel(writer, index=False, sheet_name=f"D{d.index + 1}_IdealErr")
                except Exception as e:
                    self._status(f"Could not write Drone {d.index + 1} Excel sheets: {e}")

            try:
                self._save_3d_flight_path_plot_for_drone(d, png_path, f"Drone {d.index + 1} - {self.current_run_name} - {self.nav_source_in_use}")
            except Exception as e:
                self._status(f"Could not save Drone {d.index + 1} 3D plot: {e}")

        if pd is not None and writer is not None:
            try:
                pd.DataFrame(summary_rows, columns=["field", "value"]).to_excel(writer, index=False, sheet_name="Summary")
                writer.close()
                self._status(f"Saved formation Excel summary: {excel_path}")
            except Exception as e:
                self._status(f"Could not save Excel summary: {e}")

        self._status(f"Run folder: {folder}")


    def _ideal_polyline_points_for_drone(self, drone: DroneState, dense: bool = False):
        """Called ideal shape for this drone using the GUI leader center plus formation offset."""
        shape = (self.current_run_name or "").lower()
        size = float(self.current_run_size or 0.0)
        center = self._shape_center_for_drone(drone, self.current_shape_center_leader)
        cx, cy, z = center

        if shape == "square":
            half = size / 2.0
            return [
                (cx - half, cy - half, z),
                (cx + half, cy - half, z),
                (cx + half, cy + half, z),
                (cx - half, cy + half, z),
                (cx - half, cy - half, z),
            ]

        if shape == "triangle":
            h = (math.sqrt(3) / 2.0) * size
            return [
                (cx, cy + (2.0 / 3.0) * h, z),
                (cx - size / 2.0, cy - (1.0 / 3.0) * h, z),
                (cx + size / 2.0, cy - (1.0 / 3.0) * h, z),
                (cx, cy + (2.0 / 3.0) * h, z),
            ]

        if shape == "circle":
            radius = size / 2.0
            n = 240 if dense else 72
            return [
                (cx + radius * math.cos(2.0 * math.pi * i / n),
                 cy + radius * math.sin(2.0 * math.pi * i / n),
                 z)
                for i in range(n + 1)
            ]

        return []

    def _nearest_point_on_segment_2d(self, px, py, ax, ay, bx, by):
        vx = bx - ax
        vy = by - ay
        wx = px - ax
        wy = py - ay
        denom = vx * vx + vy * vy
        if denom <= 1e-12:
            return ax, ay
        t = max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
        return ax + t * vx, ay + t * vy

    def _nearest_ideal_point(self, x, y, z, drone: DroneState):
        shape = (self.current_run_name or "").lower()
        size = float(self.current_run_size or 0.0)
        cx, cy, cz = self._shape_center_for_drone(drone, self.current_shape_center_leader)

        if shape == "circle" and size > 0.0:
            radius = size / 2.0
            dx = x - cx
            dy = y - cy
            norm = math.hypot(dx, dy)
            if norm <= 1e-12:
                return cx + radius, cy, cz
            return cx + radius * dx / norm, cy + radius * dy / norm, cz

        pts = self._ideal_polyline_points_for_drone(drone, dense=False)
        if len(pts) < 2:
            return cx, cy, cz

        best = None
        best_d2 = float("inf")
        for a, b in zip(pts[:-1], pts[1:]):
            ix, iy = self._nearest_point_on_segment_2d(x, y, a[0], a[1], b[0], b[1])
            d2 = (x - ix) ** 2 + (y - iy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = (ix, iy, cz)
        return best

    def _build_ideal_error_dataframe_for_drone(self, drone: DroneState):
        if pd is None or np is None:
            return None

        # Use the active flight tracking source for the called-shape error.
        # For OptiTrack navigation, this uses OptiTrack XYZ. For Lighthouse navigation,
        # this uses the logged Lighthouse navigation estimate.
        samples = drone.ot_samples if self.nav_source_in_use == NAV_MOCAP else drone.lh_samples
        source_label = "OptiTrack" if self.nav_source_in_use == NAV_MOCAP else "Lighthouse"
        if len(samples) < 2:
            return None

        rows = []
        for s in samples:
            try:
                x = float(s["x_m"])
                y = float(s["y_m"])
                z = float(s["z_m"])
            except Exception:
                continue

            ix, iy, iz = self._nearest_ideal_point(x, y, z, drone)
            ex = x - ix
            ey = y - iy
            ez = z - iz
            e2d = math.sqrt(ex * ex + ey * ey)
            e3d = math.sqrt(ex * ex + ey * ey + ez * ez)
            rows.append({
                "pc_time_s": s.get("pc_time_s", ""),
                "source_used_for_error": source_label,
                "actual_x_m": x,
                "actual_y_m": y,
                "actual_z_m": z,
                "ideal_x_m": ix,
                "ideal_y_m": iy,
                "ideal_z_m": iz,
                "ideal_error_x_m": ex,
                "ideal_error_y_m": ey,
                "ideal_error_z_m": ez,
                "ideal_error_2d_m": e2d,
                "ideal_error_3d_m": e3d,
            })

        if not rows:
            return None
        return pd.DataFrame(rows)

    def _save_ideal_overlay_plot_for_drone(self, drone: DroneState, ideal_df, png_path: str):
        if plt is None or ideal_df is None or len(ideal_df) == 0:
            return

        pts = self._ideal_polyline_points_for_drone(drone, dense=True)
        if len(pts) < 2:
            return

        ideal_x = [p[0] for p in pts]
        ideal_y = [p[1] for p in pts]
        actual_x = ideal_df["actual_x_m"].to_numpy(dtype=float)
        actual_y = ideal_df["actual_y_m"].to_numpy(dtype=float)

        mean_2d = float(ideal_df["ideal_error_2d_m"].mean())
        rmse_2d = float(np.sqrt((ideal_df["ideal_error_2d_m"] ** 2).mean()))
        max_2d = float(ideal_df["ideal_error_2d_m"].max())
        center = self._shape_center_for_drone(drone, self.current_shape_center_leader)

        fig, ax = plt.subplots(figsize=(8.5, 8.0))
        ax.plot(ideal_x, ideal_y, linestyle="--", label="Ideal called shape")
        ax.plot(actual_x, actual_y, label="Actual flight path")
        ax.scatter([center[0]], [center[1]], marker="x", label="Called shape center")
        ax.set_title(
            f"Drone {drone.index + 1} {self.current_run_name} ideal overlay\n"
            f"mean={mean_2d:.4f} m, RMSE={rmse_2d:.4f} m, max={max_2d:.4f} m"
        )
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True)
        ax.axis("equal")
        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig(png_path, dpi=200)
        plt.close(fig)
        self._status(f"Saved Drone {drone.index + 1} ideal overlay plot: {png_path}")

    def _save_3d_flight_path_plot_for_drone(self, drone: DroneState, png_path: str, title: str):
        if plt is None or not drone.lh_samples or not drone.ot_samples:
            return

        lh_x = [float(s["x_m"]) for s in drone.lh_samples if s["x_m"] != ""]
        lh_y = [float(s["y_m"]) for s in drone.lh_samples if s["y_m"] != ""]
        lh_z = [float(s["z_m"]) for s in drone.lh_samples if s["z_m"] != ""]

        ot_x = [float(s["x_m"]) for s in drone.ot_samples if s["x_m"] != ""]
        ot_y = [float(s["y_m"]) for s in drone.ot_samples if s["y_m"] != ""]
        ot_z = [float(s["z_m"]) for s in drone.ot_samples if s["z_m"] != ""]

        if not lh_x or not ot_x:
            return

        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(lh_x, lh_y, lh_z, label="Lighthouse")
        ax.plot(ot_x, ot_y, ot_z, label="OptiTrack")
        ax.set_title(title)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(png_path, dpi=200)
        plt.close(fig)
        self._status(f"Saved Drone {drone.index + 1} 3D plot: {png_path}")

    # -------------------------------------------------
    # Formation flight control
    # -------------------------------------------------

    def takeoff_formation(self):
        self.busy = True
        try:
            drones = self.connected_drones()
            if not drones:
                self._status("No enabled drones are connected.")
                return
            if any(d.in_air for d in drones):
                self._status("At least one enabled drone is already in the air.")
                return

            follow_dist = self._follow_distance()
            if follow_dist < MIN_SAFE_FOLLOW_DISTANCE_M:
                self._status(f"Follow distance must be at least {MIN_SAFE_FOLLOW_DISTANCE_M:.2f} m.")
                return

            selected_nav = self._selected_nav_source()
            self.nav_source_in_use = selected_nav
            self._status(f"Preparing formation takeoff using {selected_nav} navigation.")

            if selected_nav == NAV_MOCAP:
                # Do not depend on the global newFrame flag. If the enabled drone has
                # fresh rigid-body XYZ, OptiTrack is usable for external-position control.
                if not self.ot_connected:
                    self._status("Motion Capture navigation selected, but OptiTrack client is not connected.")
                    return
                if not self._all_enabled_rb_seen(require_fresh=True):
                    self._status("Motion Capture navigation selected, but the enabled drone RB ID does not have fresh OptiTrack XYZ data.")
                    self._status("Check that only Drone 1 is enabled, its RB ID is correct, and OT XYZ is changing in the live display.")
                    return
                self.start_extpos_feed()
            else:
                self.stop_extpos_feed()

            for d in drones:
                self._set_nav_params_for_drone(d, selected_nav)
                self.restart_live_logging_for_drone(d)

            for d in drones:
                self.reset_estimator_for_drone(d)

            if selected_nav == NAV_MOCAP and not self._all_enabled_rb_seen(require_fresh=True):
                self._status("OptiTrack sample became stale after estimator reset.")
                return

            height = self._safe_float(self.height_var, "Takeoff Height", minimum=0.1)
            self.wp_z_var.set(f"{height:.2f}")

            # Leader origin is (0,0,height). Followers start behind the leader by follow distance.
            for d in drones:
                ox, oy, oz = self._formation_offset_for_drone(d.index)
                d.origin_x = ox
                d.origin_y = oy
                d.origin_z = height
                d.hover_x = ox
                d.hover_y = oy
                d.hover_z = height

            # Take off all drones at nearly the same time so no follower moves first.
            # Each Crazyflie command is launched in its own thread because some cflib
            # commander calls block while the motion is executing.
            errors = []
            start_barrier = threading.Barrier(len(drones) + 1)

            def takeoff_one(d):
                try:
                    self._status(
                        f"Drone {d.index + 1}: ready for simultaneous takeoff to "
                        f"X={d.origin_x:.2f}, Y={d.origin_y:.2f}, Z={height:.2f}"
                    )
                    start_barrier.wait(timeout=5.0)
                    d.pc = PositionHlCommander(
                        d.scf,
                        x=d.origin_x,
                        y=d.origin_y,
                        z=0.0,
                        default_height=height,
                        controller=PositionHlCommander.CONTROLLER_PID,
                    )
                    d.pc.__enter__()
                    d.in_air = True
                except Exception as e:
                    errors.append(f"Drone {d.index + 1}: {e}")

            threads = []
            for d in drones:
                t = threading.Thread(target=takeoff_one, args=(d,), daemon=True)
                t.start()
                threads.append(t)

            time.sleep(0.2)
            self._status("Starting simultaneous formation takeoff.")
            start_barrier.wait(timeout=5.0)

            for t in threads:
                t.join(timeout=8.0)

            if errors:
                raise RuntimeError("; ".join(errors))

            time.sleep(1.0)
            self._status(f"Formation took off. Drones are spaced {follow_dist:.2f} m apart on the {self.axis_var.get()} axis.")
            self._update_ready_status()
        finally:
            self.busy = False

    def land_formation(self):
        self.busy = True
        try:
            drones = [d for d in self.connected_drones() if d.in_air]
            if not drones:
                self._status("No enabled drone is in the air.")
                return

            if self.logging_active:
                self.stop_run_logging()

            self.stop_low_level_hover_stream()

            # Land leader first or all? For spacing, followers first is usually safer because leader remains reference.
            for d in sorted(drones, key=lambda x: x.index, reverse=True):
                try:
                    self._status(f"Drone {d.index + 1}: landing.")
                    if d.pc is not None:
                        d.pc.__exit__(None, None, None)
                        d.pc = None
                    d.in_air = False
                    try:
                        d.cf.platform.send_arming_request(False)
                    except Exception:
                        pass
                    time.sleep(0.7)
                except Exception as e:
                    self._status(f"Drone {d.index + 1}: landing error: {e}")

            self.stop_extpos_feed()
            self._status("Formation landed.")
            self._update_ready_status()
        finally:
            self.busy = False

    def emergency_stop_all(self):
        self.busy = True
        try:
            self._status("EMERGENCY STOP ALL requested.")

            if self.logging_active:
                self.stop_run_logging()

            self.stop_low_level_hover_stream()

            for d in self.connected_drones():
                try:
                    if d.cf:
                        try:
                            d.cf.high_level_commander.stop()
                        except Exception:
                            pass
                        try:
                            d.cf.commander.send_stop_setpoint()
                        except Exception:
                            pass
                        try:
                            d.cf.platform.send_arming_request(False)
                        except Exception:
                            pass
                    d.in_air = False
                    d.pc = None
                except Exception:
                    pass

            self.stop_extpos_feed()
            self._status("Emergency stop commands sent to all connected drones.")
            self._update_ready_status()
        finally:
            self.busy = False

    def goto_formation_waypoint(self):
        self.busy = True
        try:
            self._require_formation_ready_for_flight()

            x = self._safe_float(self.wp_x_var, "Leader Waypoint X")
            y = self._safe_float(self.wp_y_var, "Leader Waypoint Y")
            z = self._safe_float(self.wp_z_var, "Leader Waypoint Z", minimum=0.05)
            speed = self._safe_float(self.speed_var, "Flight Speed", minimum=0.05)

            leader_target = (x, y, z)
            self._status(f"Moving formation. Leader target X={x:.2f}, Y={y:.2f}, Z={z:.2f}")
            self._go_to_formation_target(leader_target, speed)
            self._status("Formation waypoint reached.")
        finally:
            self.busy = False

    def return_formation_to_origin(self):
        self.busy = True
        try:
            self._require_formation_ready_for_flight()
            speed = self._safe_float(self.speed_var, "Flight Speed", minimum=0.05)
            self._status("Returning formation to origin.")
            self._go_to_formation_target((0.0, 0.0, self.height_or_current_z()), speed)
            self._status("Formation returned to origin.")
        finally:
            self.busy = False

    def height_or_current_z(self):
        leader = self.drones[0]
        return leader.hover_z if leader.hover_z is not None else self._safe_float(self.height_var, "Takeoff Height", minimum=0.1)

    def fly_shape_formation(self, shape_name: str):
        self.busy = True
        try:
            self._require_formation_ready_for_flight()

            size = self._safe_float(self.size_var, "Shape Size", minimum=0.05)
            speed = self._safe_float(self.speed_var, "Flight Speed", minimum=0.05)
            z = self.drones[0].hover_z
            self.current_shape_center_leader = self._leader_shape_center(z)

            self._status(
                f"Flying {shape_name} formation centered at leader "
                f"X={self.current_shape_center_leader[0]:.2f}, Y={self.current_shape_center_leader[1]:.2f}, Z={self.current_shape_center_leader[2]:.2f}; "
                f"leader size={size:.2f} m, "
                f"speed={speed:.2f} m/s, follow distance={self._follow_distance():.2f} m, "
                f"using {self.nav_source_in_use} navigation."
            )

            self.start_run_logging(shape_name, size)
            time.sleep(0.2)

            if shape_name == "circle":
                # Circle is flown with a continuous position-setpoint stream instead
                # of many blocking go_to commands. This removes most of the
                # stop-and-go behavior at each small waypoint.
                self._fly_smooth_circle_formation(size, z, speed)
                self._status("Hover stream is active; now saving run data while drones keep receiving hold setpoints.")
            else:
                leader_points = self.make_shape_points(shape_name, size, z)
                for p in leader_points:
                    self._go_to_formation_target(p, speed)

                # After the called shape, return/hold at the GUI-entered shape center, not at takeoff origin.
                self._go_to_formation_target(self.current_shape_center_leader, speed)

            self.stop_run_logging()
            self._status(f"{shape_name.capitalize()} formation complete. Hovering at current center.")
        finally:
            self.busy = False

    def _require_formation_ready_for_flight(self):
        drones = self.connected_drones()
        if not drones:
            raise RuntimeError("No enabled drones are connected.")
        if not all(d.in_air and d.pc is not None for d in drones):
            raise RuntimeError("Take off the formation first.")
        if self.nav_source_in_use == NAV_MOCAP and not self._all_enabled_rb_seen(require_fresh=True):
            raise RuntimeError("Motion Capture navigation is active, but at least one OptiTrack rigid body is stale.")
        if self._follow_distance() < MIN_SAFE_FOLLOW_DISTANCE_M:
            raise RuntimeError(f"Follow distance must be at least {MIN_SAFE_FOLLOW_DISTANCE_M:.2f} m.")

    def _fly_smooth_circle_formation(self, size: float, z: float, speed: float):
        """Fly a smoother circle by streaming setpoints at a fixed rate.

        PositionHlCommander.go_to() is good for corners, but for a circle it can
        make the drones pause at each small waypoint. This function moves the
        formation to the circle start once, then sends continuous position
        setpoints around the circle so the leader and followers move together.
        """
        drones = self.connected_drones()
        if not drones:
            raise RuntimeError("No connected drones available for smooth circle.")

        cx, cy, z = self.current_shape_center_leader
        radius = size / 2.0
        if radius <= 0.0:
            raise RuntimeError("Circle radius must be greater than zero.")

        # Start on the +X side of the circle, like the plotted ideal circle.
        start = (cx + radius, cy, z)
        self._status("Moving formation to smooth circle start point.")
        self._go_to_formation_target(start, speed)

        circumference = 2.0 * math.pi * radius
        circle_time_s = max(circumference / speed, 3.0)

        # 25 Hz gives a smooth path without flooding the radio link too badly.
        setpoint_hz = 25.0
        dt = 1.0 / setpoint_hz
        steps = max(int(circle_time_s * setpoint_hz), 80)
        yaw_deg = 0.0

        self._status(
            f"Streaming smooth circle setpoints: {steps} points over {circle_time_s:.1f} s."
        )

        t_start = time.perf_counter()
        errors = []

        for i in range(steps + 1):
            if self.nav_source_in_use == NAV_MOCAP and not self._all_enabled_rb_seen(require_fresh=True):
                raise RuntimeError("OptiTrack rigid body became stale during smooth circle flight.")

            angle = 2.0 * math.pi * i / steps
            leader_target = (cx + radius * math.cos(angle), cy + radius * math.sin(angle), z)

            targets = {}
            for d in drones:
                targets[d.index] = self._target_for_drone_from_leader_target(d, leader_target)
            self._check_predicted_spacing(targets)

            # Send all drone setpoints back-to-back each tick. This keeps them
            # time-aligned much better than blocking go_to commands.
            for d in drones:
                tx, ty, tz = targets[d.index]
                try:
                    d.cf.commander.send_position_setpoint(tx, ty, tz, yaw_deg)
                except Exception as e:
                    errors.append(f"Drone {d.index + 1}: {e}")

            if errors:
                raise RuntimeError("; ".join(errors[:3]))

            target_time = t_start + i * dt
            sleep_s = target_time - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

        # Do NOT stop the low-level setpoint stream abruptly here. If the stream
        # stops, the Crazyflie commander watchdog can stop the motors before the
        # normal PositionHlCommander has cleanly taken control again. Instead:
        #   1) hold the final circle point with streamed setpoints,
        #   2) stream a smooth return to the circle center,
        #   3) hold the center,
        #   4) notify that low-level setpoints are finished,
        #   5) send a normal high-level go_to/hover command.
        final_leader = (cx + radius, cy, z)
        self._stream_formation_hold(final_leader, duration_s=0.8, hz=setpoint_hz)

        self._status("Smooth circle complete. Streaming safe return to circle center.")
        self._stream_formation_line(final_leader, (cx, cy, z), speed=speed, hz=setpoint_hz)
        self._stream_formation_hold((cx, cy, z), duration_s=1.5, hz=setpoint_hz)

        # Keep streaming the center hover after the shape is complete. This avoids
        # the short command gap that caused the drones to drop at the end of the
        # smooth circle. The stream stays active until the user clicks Land,
        # Emergency Stop, Waypoint, Return, or another shape.
        for d in drones:
            tx, ty, tz = self._target_for_drone_from_leader_target(d, (cx, cy, z))
            d.hover_x, d.hover_y, d.hover_z = tx, ty, tz

        # Start a stronger continuous hover stream before any logging cleanup happens.
        # This stream intentionally does NOT depend on fresh OptiTrack packets;
        # the estimator already receives extpos from the extpos thread. If this
        # hover stream pauses because of a temporary RB freshness check, the
        # Crazyflie commander watchdog can cut thrust and the drone drops.
        self.start_low_level_hover_stream((cx, cy, z), hz=50.0)
        self._status("Smooth circle complete. Holding formation center with continuous 50 Hz hover stream.")
        time.sleep(2.0)


    def start_low_level_hover_stream(self, leader_target, hz: float = 25.0):
        """Start a background low-level hover stream for the whole formation.

        This is used after smooth-circle mode because the circle uses
        send_position_setpoint(). The Crazyflie needs that stream to continue;
        if it stops abruptly, the watchdog can cut thrust and the drone drops.
        """
        self.stop_low_level_hover_stream()

        drones = self.connected_drones()
        if not drones:
            return

        self.low_level_hover_stop_event.clear()
        self.low_level_hover_running = True
        dt = 1.0 / max(hz, 1.0)
        yaw_deg = 0.0

        def worker():
            while not self.low_level_hover_stop_event.is_set():
                try:
                    # Do not pause this safety hover stream just because an
                    # OptiTrack frame is briefly stale. Pausing the setpoint stream
                    # is more dangerous because the commander watchdog may stop
                    # thrust. The separate extpos thread is still responsible for
                    # feeding fresh mocap positions to the estimator.
                    current_drones = [d for d in self.connected_drones() if d.in_air and d.cf is not None]
                    if not current_drones:
                        break

                    targets = {}
                    for d in current_drones:
                        targets[d.index] = self._target_for_drone_from_leader_target(d, leader_target)

                    for d in current_drones:
                        tx, ty, tz = targets[d.index]
                        d.cf.commander.send_position_setpoint(tx, ty, tz, yaw_deg)
                        d.hover_x, d.hover_y, d.hover_z = tx, ty, tz
                except Exception:
                    pass

                time.sleep(dt)

            self.low_level_hover_running = False

        self.low_level_hover_thread = threading.Thread(target=worker, daemon=True)
        self.low_level_hover_thread.start()

    def stop_low_level_hover_stream(self):
        if not self.low_level_hover_running:
            return

        self.low_level_hover_stop_event.set()
        if self.low_level_hover_thread is not None and self.low_level_hover_thread.is_alive():
            self.low_level_hover_thread.join(timeout=0.5)
        self.low_level_hover_thread = None
        self.low_level_hover_running = False

        for d in self.connected_drones():
            try:
                if d.cf is not None:
                    d.cf.commander.send_notify_setpoint_stop()
                    time.sleep(0.02)
            except Exception:
                pass


    def _stream_formation_hold(self, leader_target, duration_s: float, hz: float = 25.0):
        """Continuously send position setpoints so the drones keep holding position."""
        drones = self.connected_drones()
        if not drones:
            return

        dt = 1.0 / max(hz, 1.0)
        steps = max(int(duration_s * hz), 1)
        yaw_deg = 0.0

        for i in range(steps):
            if self.nav_source_in_use == NAV_MOCAP and not self._all_enabled_rb_seen(require_fresh=True):
                raise RuntimeError("OptiTrack rigid body became stale while holding formation.")

            targets = {}
            for d in drones:
                targets[d.index] = self._target_for_drone_from_leader_target(d, leader_target)
            self._check_predicted_spacing(targets)

            for d in drones:
                tx, ty, tz = targets[d.index]
                d.cf.commander.send_position_setpoint(tx, ty, tz, yaw_deg)

            time.sleep(dt)

    def _stream_formation_line(self, leader_start, leader_end, speed: float, hz: float = 25.0):
        """Smoothly stream a straight-line formation move without stopping setpoints."""
        drones = self.connected_drones()
        if not drones:
            return

        distance = math.dist(leader_start, leader_end)
        duration_s = max(distance / max(speed, 0.05), 0.8)
        steps = max(int(duration_s * hz), 2)
        dt = 1.0 / max(hz, 1.0)
        yaw_deg = 0.0

        for i in range(steps + 1):
            if self.nav_source_in_use == NAV_MOCAP and not self._all_enabled_rb_seen(require_fresh=True):
                raise RuntimeError("OptiTrack rigid body became stale during streamed formation return.")

            a = i / steps
            leader_target = (
                leader_start[0] + a * (leader_end[0] - leader_start[0]),
                leader_start[1] + a * (leader_end[1] - leader_start[1]),
                leader_start[2] + a * (leader_end[2] - leader_start[2]),
            )

            targets = {}
            for d in drones:
                targets[d.index] = self._target_for_drone_from_leader_target(d, leader_target)
            self._check_predicted_spacing(targets)

            for d in drones:
                tx, ty, tz = targets[d.index]
                d.cf.commander.send_position_setpoint(tx, ty, tz, yaw_deg)

            time.sleep(dt)

    def _go_to_formation_target(self, leader_target, speed):
        # Any normal high-level move must first stop the background low-level
        # hover stream from a previous smooth circle. Otherwise low-level and
        # high-level commands fight each other.
        self.stop_low_level_hover_stream()

        drones = self.connected_drones()

        targets = {}
        for d in drones:
            targets[d.index] = self._target_for_drone_from_leader_target(d, leader_target)

        # Safety check predicted spacing before command.
        self._check_predicted_spacing(targets)

        # Compute how long the slowest drone should need.
        max_duration = 0.6
        for d in drones:
            target = targets[d.index]
            current = (d.hover_x, d.hover_y, d.hover_z)
            distance = math.dist(current, target)
            max_duration = max(max_duration, distance / speed)

        # Send every drone its target at nearly the same time. This fixes the old
        # behavior where follower drones moved first and the leader moved last.
        errors = []
        start_barrier = threading.Barrier(len(drones) + 1)

        def command_one(d):
            try:
                target = targets[d.index]
                self._status(
                    f"Drone {d.index + 1}: ready go_to X={target[0]:.2f}, "
                    f"Y={target[1]:.2f}, Z={target[2]:.2f}"
                )
                start_barrier.wait(timeout=5.0)
                d.pc.go_to(target[0], target[1], target[2], velocity=speed)
            except Exception as e:
                errors.append(f"Drone {d.index + 1}: {e}")

        threads = []
        for d in drones:
            t = threading.Thread(target=command_one, args=(d,), daemon=True)
            t.start()
            threads.append(t)

        time.sleep(0.05)
        self._status("Sending simultaneous formation move command.")
        start_barrier.wait(timeout=5.0)

        # If go_to blocks, these joins wait for each drone command. If go_to does
        # not block, the extra sleep below still gives the motion time to complete.
        for t in threads:
            t.join(timeout=max_duration + 2.0)

        time.sleep(max_duration + 0.20)

        if errors:
            raise RuntimeError("; ".join(errors))

        for d in drones:
            tx, ty, tz = targets[d.index]
            d.hover_x = tx
            d.hover_y = ty
            d.hover_z = tz

    def _check_predicted_spacing(self, targets):
        keys = list(targets.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a = targets[keys[i]]
                b = targets[keys[j]]
                dist = math.dist(a, b)
                if dist < MIN_SAFE_FOLLOW_DISTANCE_M:
                    raise RuntimeError(
                        f"Predicted spacing between Drone {keys[i] + 1} and Drone {keys[j] + 1} is "
                        f"{dist:.2f} m, below the safety minimum {MIN_SAFE_FOLLOW_DISTANCE_M:.2f} m."
                    )

    def make_shape_points(self, shape_name: str, size: float, z: float):
        # Shape center comes from the GUI leader shape-center inputs.
        cx, cy, z = self.current_shape_center_leader

        if shape_name == "square":
            half = size / 2.0
            return [
                (cx - half, cy - half, z),
                (cx + half, cy - half, z),
                (cx + half, cy + half, z),
                (cx - half, cy + half, z),
                (cx - half, cy - half, z),
            ]

        if shape_name == "triangle":
            h = (math.sqrt(3) / 2.0) * size
            return [
                (cx, cy + (2.0 / 3.0) * h, z),
                (cx - size / 2.0, cy - (1.0 / 3.0) * h, z),
                (cx + size / 2.0, cy - (1.0 / 3.0) * h, z),
                (cx, cy + (2.0 / 3.0) * h, z),
            ]

        if shape_name == "circle":
            radius = size / 2.0
            points = []
            num_points = 28
            for i in range(num_points + 1):
                angle = 2.0 * math.pi * i / num_points
                x = cx + radius * math.cos(angle)
                y = cy + radius * math.sin(angle)
                points.append((x, y, z))
            return points

        raise ValueError(f"Unknown shape: {shape_name}")

    # -------------------------------------------------
    # Shutdown
    # -------------------------------------------------

    def on_close(self):
        try:
            if self.logging_active:
                self.stop_run_logging()
        except Exception:
            pass

        try:
            for d in self.drones:
                self.stop_live_logging_for_drone(d)
        except Exception:
            pass

        try:
            self.stop_extpos_feed()
        except Exception:
            pass

        try:
            self.stop_low_level_hover_stream()
        except Exception:
            pass

        try:
            self._stop_optitrack_client()
        except Exception:
            pass

        try:
            if any(d.in_air for d in self.drones):
                if messagebox.askyesno("Drone in air", "One or more drones may still be in the air. Try to land before closing?"):
                    self.land_formation()
        except Exception:
            pass

        try:
            for d in self.drones:
                if d.scf is not None:
                    d.scf.close_link()
        except Exception:
            pass

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = MultiCrazyflieFormationGUI(root)
    root.mainloop()
