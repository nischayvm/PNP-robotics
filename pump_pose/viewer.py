from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from .data import STRIDE, Sequence, decode_depth, make_overlay, pixel_rays, write_json
from .viewer_geometry import display_quaternion, fill_pose, minimum_axis_tip, project_triad

BG = "#121821"
PANEL = "#1b2532"
INSET = "#101722"
FG = "#eef2f7"
MUTED = "#a7bacb"
ACCENT = "#66dfbd"
AXIS_COLORS = ((255, 77, 88), (83, 227, 120), (69, 146, 255))
AXIS_OUTLINE = (16, 23, 34)
AXIS_LENGTH_MM = 80
AXIS_SHIFT = 4
AXIS_SCALE = 1 << AXIS_SHIFT


class Viewer:
    def __init__(self, root):
        self.root = root
        self.sequence = None
        self.depth_dir = None
        self.checkpoint = None
        self.anchor = None
        self.anchor_frame = None
        self.seed_frame = None
        self.vertices = []
        self.outline = None
        self.mode = None
        self.playing = False
        self.play_timer = None
        self.index = 0
        self.entries = OrderedDict()
        self.observed_poses = {}
        self.pose_fills = {}
        self.fill_task = None
        self.generation = 0
        self.task = None
        self.extracting = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.loaded = (None, None, None, None)
        self.layout = {}
        self.photos = {}
        self.rgb = self.depth = self.depth_color = None
        self.source = tk.StringVar(value="Saved poses")
        self.device = tk.StringVar(value="cuda")
        self.threshold = tk.StringVar(value="0.50")
        self.fit_mm = tk.StringVar(value="15")
        self.fps = tk.StringVar(value="12")
        self.show_mask = tk.BooleanVar(value=True)
        self.fill_missing = tk.BooleanVar(value=True)
        self.axis_length_mm = tk.StringVar(value=str(AXIS_LENGTH_MM))
        self.axis_length_m = AXIS_LENGTH_MM / 1000
        self.pose_text = tk.StringVar()
        self.pose_source_text = tk.StringVar()
        self.seek_value = tk.DoubleVar(value=0)
        self.frame_value = tk.StringVar(value="000000")
        self.sequence_text = tk.StringVar(value="No sequence loaded")
        self.checkpoint_text = tk.StringVar(value="No checkpoint loaded")
        self.depth_text = tk.StringVar(value="Metric depth loads with the sequence")
        self.anchor_text = tk.StringVar(value="No anchor selected")
        self.info = tk.StringVar(value="Open a pump/video folder to begin.")
        self.pixel_text = tk.StringVar(value="")
        self.settings = ("Saved poses", "cuda", 0.5, 15.0)
        self.build()
        self.root.after(45, self.poll)

    def build(self):
        self.root.title("Pump Base Pose")
        self.root.geometry("1370x850")
        self.root.minsize(1000, 720)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=PANEL, foreground=FG, font=("Segoe UI", 10))
        style.configure("TButton", padding=(9, 5), background="#2b3b4c", foreground=FG)
        style.map("TButton", background=[("active", "#39576a"), ("pressed", "#233343")])
        style.configure("Accent.TButton", background=ACCENT, foreground=INSET)
        style.map("Accent.TButton", background=[("active", "#8aecce"), ("pressed", "#46b899")])
        style.configure("TEntry", fieldbackground=INSET, foreground=FG, insertcolor=FG)
        style.configure("TCombobox", fieldbackground=INSET, foreground=FG)
        style.map("TCombobox", fieldbackground=[("readonly", INSET)], foreground=[("readonly", FG)])
        style.configure("TCheckbutton", background=PANEL, foreground=FG)
        style.map("TCheckbutton", background=[("active", PANEL)])
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = tk.Frame(self.root, bg=BG, padx=20, pady=12)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.label(header, "Pump Base Pose", size=24, bg=BG, bold=True).pack(side="left")
        self.label(header, variable=self.sequence_text, color=MUTED, bg=BG).pack(side="right")

        sidebar_panel = tk.Frame(self.root, bg=PANEL, width=285)
        sidebar_panel.grid(row=1, column=0, padx=(14, 8), sticky="ns")
        controls = tk.Canvas(sidebar_panel, bg=PANEL, width=274, highlightthickness=0)
        scrollbar = ttk.Scrollbar(sidebar_panel, orient="vertical", command=controls.yview)
        controls.configure(yscrollcommand=scrollbar.set)
        sidebar = tk.Frame(controls, bg=PANEL, padx=13, pady=6)
        controls_content = controls.create_window((0, 0), window=sidebar, anchor="nw")
        controls.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        sidebar_panel.rowconfigure(0, weight=1)
        sidebar_panel.columnconfigure(0, weight=1)
        sidebar.bind("<Configure>", lambda _event: controls.configure(scrollregion=controls.bbox("all")))
        controls.bind("<Configure>", lambda event: controls.itemconfigure(controls_content, width=event.width))

        def scroll_sidebar(event):
            widget = event.widget
            while widget is not None:
                if widget is controls:
                    controls.yview_scroll(-int(event.delta / 120), "units")
                    return "break"
                widget = widget.master
            return None

        self.root.bind("<MouseWheel>", scroll_sidebar, add="+")
        self.section(sidebar, "Sequence")
        self.button(sidebar, "Open sequence", self.pick_sequence, "Accent.TButton")
        self.label(sidebar, variable=self.depth_text, color=MUTED, wrap=248).pack(anchor="w", pady=(6, 2))
        self.button_row(sidebar, ("Choose depth", self.pick_depth), ("Extract MKV", self.extract_depth))

        self.section(sidebar, "Pose source")
        ttk.Combobox(sidebar, textvariable=self.source, values=("Saved poses", "Neural network"),
                     state="readonly", width=24).pack(fill="x", pady=(0, 4))
        self.button(sidebar, "Choose checkpoint", self.pick_checkpoint)
        self.label(sidebar, variable=self.checkpoint_text, color=MUTED, wrap=248).pack(anchor="w", pady=(4, 0))
        form = tk.Frame(sidebar, bg=PANEL)
        form.pack(fill="x", pady=(6, 3))
        for column, (label, variable) in enumerate((
            ("Device", self.device), ("Mask cutoff", self.threshold), ("Fit mm", self.fit_mm),
        )):
            form.columnconfigure(column, weight=1)
            self.label(form, label, color=MUTED, size=9).grid(row=0, column=column, sticky="w")
            widget = (ttk.Combobox(form, textvariable=variable, values=("cuda", "cpu"), state="readonly", width=6)
                      if column == 0 else ttk.Entry(form, textvariable=variable, width=7))
            widget.grid(row=1, column=column, sticky="ew", padx=(0, 3))
        self.button(sidebar, "Apply pose settings", self.apply_settings)
        ttk.Checkbutton(sidebar, text="Show base mask", variable=self.show_mask, command=self.draw).pack(anchor="w", pady=(3, 0))
        ttk.Checkbutton(sidebar, text="Fill missing poses", variable=self.fill_missing,
                        command=self.toggle_fill).pack(anchor="w")

        self.section(sidebar, "Anchor")
        self.button_row(sidebar, ("Outline base", self.start_outline), ("Use outline", self.finish_outline))
        self.button_row(sidebar, ("Pick point", self.start_anchor), ("Clear", self.clear))
        self.label(sidebar, variable=self.anchor_text, color=MUTED, wrap=248).pack(anchor="w", pady=(6, 3))
        self.button_row(sidebar, ("Save anchor", self.save_anchor), ("Load anchor", self.load_anchor))
        axis = tk.Frame(sidebar, bg=PANEL)
        axis.pack(fill="x", pady=(6, 0))
        self.label(axis, "Axis length mm", color=MUTED).pack(side="left")
        length = ttk.Entry(axis, width=8, textvariable=self.axis_length_mm)
        length.pack(side="right")
        length.bind("<Return>", self.apply_axis_length)
        length.bind("<FocusOut>", self.apply_axis_length)

        pose_panel = tk.Frame(sidebar_panel, bg=PANEL, padx=13, pady=5)
        pose_panel.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.section(pose_panel, "Pose")
        tk.Label(pose_panel, textvariable=self.pose_text, fg=FG, bg=PANEL,
                 font=("Consolas", 9), justify="left", anchor="w").pack(fill="x")
        pose_footer = tk.Frame(pose_panel, bg=PANEL)
        pose_footer.pack(fill="x", pady=(4, 0))
        self.label(pose_footer, variable=self.pose_source_text, color=MUTED).pack(side="left")
        self.copy_button = ttk.Button(pose_footer, text="Copy pose", command=self.copy_pose)
        self.copy_button.pack(side="right")
        self.update_pose_readout(None, None)

        workspace = tk.Frame(self.root, bg=BG, padx=6)
        workspace.grid(row=1, column=1, sticky="nsew", padx=(0, 14))
        workspace.rowconfigure(1, weight=1)
        for column, (key, title) in enumerate((("rgb", "RGB"), ("depth", "Colorized depth"))):
            workspace.columnconfigure(column, weight=1, uniform="panes")
            self.label(workspace, title, size=11, bg=BG, bold=True).grid(row=0, column=column, sticky="w", pady=(0, 7))
            canvas = tk.Canvas(workspace, bg=INSET, highlightthickness=1, highlightbackground="#314252",
                               width=350, height=300, cursor="crosshair")
            canvas.grid(row=1, column=column, sticky="nsew", padx=(0, 9) if column == 0 else (0, 0))
            canvas.bind("<Configure>", lambda event: self.draw())
            canvas.bind("<Button-1>", lambda event, pane=key: self.click(pane, event))
            canvas.bind("<Motion>", lambda event, pane=key: self.hover(pane, event))
            canvas.bind("<Leave>", lambda event: self.pixel_text.set(""))
            setattr(self, f"{key}_canvas", canvas)

        timeline = tk.Frame(workspace, bg=PANEL, padx=12, pady=8)
        timeline.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        timeline.columnconfigure(3, weight=1)
        ttk.Button(timeline, text="‹", width=3, command=lambda: self.step(-1)).grid(row=0, column=0)
        self.play_button = ttk.Button(timeline, text="Play", width=7, command=self.toggle_play)
        self.play_button.grid(row=0, column=1, padx=4)
        ttk.Button(timeline, text="›", width=3, command=lambda: self.step(1)).grid(row=0, column=2)
        self.slider = ttk.Scale(timeline, from_=0, to=1, variable=self.seek_value, command=self.seek)
        self.slider.grid(row=0, column=3, sticky="ew", padx=12)
        field = ttk.Entry(timeline, width=8, textvariable=self.frame_value)
        field.grid(row=0, column=4, padx=(0, 4))
        field.bind("<Return>", lambda event: self.go())
        ttk.Button(timeline, text="Go", width=4, command=self.go).grid(row=0, column=5)
        ttk.Entry(timeline, width=4, textvariable=self.fps).grid(row=0, column=6, padx=(10, 4))
        self.label(timeline, "fps", color=MUTED).grid(row=0, column=7)
        footer = tk.Frame(self.root, bg=BG, padx=19, pady=9)
        footer.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.label(footer, variable=self.info, bg=BG, color=FG).pack(side="left")
        self.label(footer, variable=self.pixel_text, bg=BG, color=MUTED).pack(side="right")

    @staticmethod
    def label(parent, text="", *, variable=None, color=FG, bg=PANEL, size=10, bold=False, wrap=0):
        return tk.Label(parent, text=text, textvariable=variable, fg=color, bg=bg,
                        font=("Segoe UI", size, "bold" if bold else "normal"), wraplength=wrap,
                        justify="left")

    def section(self, parent, text):
        self.label(parent, text, size=12, bold=True).pack(anchor="w", pady=(8, 4))

    @staticmethod
    def button(parent, text, action, style="TButton"):
        ttk.Button(parent, text=text, command=action, style=style).pack(fill="x", pady=2)

    def button_row(self, parent, *items):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=2)
        for index, (name, command) in enumerate(items):
            row.columnconfigure(index, weight=1)
            ttk.Button(row, text=name, command=command).grid(row=0, column=index, sticky="ew", padx=(0, 3))

    def error(self, error):
        self.info.set(str(error))
        messagebox.showerror("Pump Base Pose", str(error), parent=self.root)

    def pick_sequence(self):
        path = filedialog.askdirectory(title="Choose the pump/video folder", parent=self.root)
        if path:
            self.open_sequence(path)

    def open_sequence(self, path, depth_dir=None, *, preserve_frame=False):
        try:
            sequence = Sequence(path, depth_dir, require_depth=False)
            if depth_dir:
                sequence.require_depth()
        except (ValueError, OSError) as error:
            self.error(error)
            return False
        previous_index = self.index if preserve_frame else 0
        self.stop()
        self.sequence = sequence
        self.depth_dir = depth_dir
        self.clear(redraw=False)
        self.invalidate()
        self.sequence_text.set(f"{sequence.path.parent.name} / {sequence.path.name}   •   {len(sequence.ids)} frames")
        self.depth_text.set(f"{len(sequence.depth_paths)} / {len(sequence.ids)} metric depth frames")
        self.slider.configure(to=max(1, len(sequence.ids) - 1))
        self.change_frame(previous_index)
        return True

    def pick_depth(self):
        if not self.sequence:
            self.info.set("Open a sequence first.")
            return
        folder = filedialog.askdirectory(title="Choose the 16-bit depth PNG folder", parent=self.root)
        if folder:
            self.open_sequence(self.sequence.path, folder, preserve_frame=True)

    def extract_depth(self):
        if not self.sequence or self.extracting:
            return
        parent = filedialog.askdirectory(title="Choose a workspace for the extracted depth", parent=self.root)
        if not parent:
            return
        destination = Path(parent) / "metric_depth"
        self.stop()
        sequence_path = self.sequence.path
        self.extracting = (sequence_path, destination, self.executor.submit(decode_depth, sequence_path, destination))
        self.info.set("Extracting the lossless depth video…")

    def pick_checkpoint(self):
        path = filedialog.askopenfilename(title="Choose a pump model checkpoint", filetypes=[("PyTorch checkpoint", "*.pt")],
                                          parent=self.root)
        if path:
            self.checkpoint = Path(path)
            self.checkpoint_text.set(self.checkpoint.name)
            self.source.set("Neural network")
            self.apply_settings(reset=True)

    def invalidate(self):
        self.entries.clear()
        self.observed_poses.clear()
        self.pose_fills.clear()
        self.cancel_fill()
        self.generation += 1

    def cancel_fill(self):
        if self.fill_task is not None:
            self.fill_task[2].set()

    def toggle_fill(self):
        if not self.fill_missing.get():
            self.cancel_fill()
        self.update_pose()
        self.draw()

    def apply_axis_length(self, _event):
        try:
            value = float(self.axis_length_mm.get())
            if not np.isfinite(value) or value <= 0:
                raise ValueError
        except ValueError:
            self.axis_length_mm.set(f"{self.axis_length_m * 1000:g}")
            self.info.set("Axis length must be positive.")
            return
        self.axis_length_m = value / 1000
        self.draw()

    def apply_settings(self, reset=False):
        try:
            threshold, tolerance = float(self.threshold.get()), float(self.fit_mm.get())
            if not (0 < threshold <= 1 and np.isfinite(tolerance) and tolerance > 0):
                raise ValueError("Mask cutoff must be in (0, 1] and fit tolerance must be positive.")
            settings = (self.source.get(), self.device.get(), threshold, tolerance)
            if settings[0] == "Neural network" and not self.checkpoint:
                raise ValueError("Choose a model checkpoint before using neural network poses.")
        except ValueError as error:
            self.error(error)
            return
        if reset or settings != self.settings:
            self.invalidate()
            self.settings = settings
        self.update_pose()
        self.draw()

    def change_frame(self, position):
        if not self.sequence:
            return
        if position != self.index:
            self.cancel_fill()
        self.index = min(max(position, 0), len(self.sequence.ids) - 1)
        index = self.current_frame()
        self.seek_value.set(self.index)
        self.frame_value.set(f"{index:06d}")
        self.rgb = self.depth = self.depth_color = None
        try:
            self.rgb = self.sequence.rgb(index)
            self.depth = self.sequence.depth(index) if index in self.sequence.depth_paths else None
            self.depth_color = self.sequence.colors(index, self.depth)
        except (ValueError, OSError) as error:
            self.info.set(str(error))
            self.stop()
            self.draw()
            return
        self.update_pose()
        self.draw()

    def current_frame(self):
        return self.sequence.ids[self.index]

    def seek(self, value):
        position = round(float(value))
        if self.sequence and position != self.index:
            self.stop()
            self.change_frame(position)

    def step(self, amount):
        self.stop()
        self.change_frame(self.index + amount)

    def go(self):
        if self.sequence:
            try:
                index = self.sequence.ids.index(int(self.frame_value.get()))
            except ValueError:
                self.info.set("Enter an available frame ID.")
                return
            self.stop()
            self.change_frame(index)

    def stop(self):
        self.playing = False
        if self.play_timer is not None:
            self.root.after_cancel(self.play_timer)
            self.play_timer = None
        self.play_button.configure(text="Play")

    def toggle_play(self):
        if not self.sequence:
            return
        if self.playing:
            self.stop()
            return
        try:
            fps = float(self.fps.get())
            if not 0 < fps <= 60:
                raise ValueError
        except ValueError:
            self.info.set("Playback rate must be between 0 and 60 fps.")
            return
        if self.index == len(self.sequence.ids) - 1:
            self.change_frame(0)
        self.playing = True
        self.play_button.configure(text="Pause")
        self.play_timer = self.root.after(round(1000 / fps), self.advance, fps)

    def advance(self, fps):
        self.play_timer = None
        if not self.playing:
            return
        if self.index + 1 >= len(self.sequence.ids):
            self.stop()
            return
        index = self.current_frame()
        waiting = (self.fill_missing.get() and index in self.observed_poses
                   and self.observed_poses[index] is None and index not in self.pose_fills)
        if not waiting and (self.settings[0] == "Saved poses" or index in self.entries):
            self.change_frame(self.index + 1)
        self.play_timer = self.root.after(round(1000 / fps), self.advance, fps)

    def infer(self, checkpoint, settings, rgb, depth, k, region):
        from .model import load_model, predict_frame, resolve_device

        _, device_name, threshold, fit_mm = settings
        if self.loaded[:2] != (checkpoint, device_name):
            device = resolve_device(device_name)
            model, geometry = load_model(checkpoint, device)
            self.loaded = (checkpoint, device_name, device, (model, geometry))
        _, _, device, (model, geometry) = self.loaded
        return predict_frame(model, geometry, device, rgb, depth, k, threshold=threshold,
                             tolerance_mm=fit_mm, region=region)

    def cache(self, index, outcome):
        self.entries[index] = outcome
        result, _ = outcome
        self.observed_poses[index] = (
            np.asarray(result["pose"]) if result["status"] in ("ok", "Saved ground truth")
            and result["pose"] is not None else None
        )
        self.entries.move_to_end(index)
        if len(self.entries) > 36:
            self.entries.popitem(last=False)

    def update_pose(self):
        if not self.sequence or self.rgb is None or self.extracting:
            return
        index = self.current_frame()
        if index in self.entries:
            self.show_status(index)
            self.schedule_fill(index)
            return
        if self.settings[0] == "Saved poses":
            try:
                pose = self.sequence.pose(index)
                self.cache(index, ({"status": "Saved ground truth", "pose": pose.tolist()}, None))
            except (ValueError, OSError) as error:
                self.cache(index, ({"status": str(error), "pose": None}, None))
            self.show_status(index)
            self.schedule_fill(index)
        elif self.depth is None:
            self.cache(index, ({"status": "Metric depth is required for inference", "pose": None}, None))
            self.show_status(index)
            self.schedule_fill(index)
        elif not self.task:
            region = self.outline if index == self.seed_frame else None
            pending = self.executor.submit(self.infer, self.checkpoint, self.settings,
                                           self.rgb, self.depth, self.sequence.k, region)
            self.task = (self.generation, index, pending)
            self.info.set(f"{index:06d}  •  Estimating base pose…")
        else:
            self.info.set(f"{index:06d}  •  Waiting for inference…")

    def schedule_fill(self, index):
        if (not self.fill_missing.get() or self.observed_poses[index] is not None
                or index in self.pose_fills or self.fill_task is not None or self.task is not None):
            return
        cancelled = Event()
        pending = self.executor.submit(
            self.search_fill, self.sequence, self.index, self.checkpoint, self.settings,
            self.seed_frame, self.outline, self.observed_poses.copy(), cancelled,
        )
        self.fill_task = (self.generation, index, cancelled, pending)

    def search_fill(self, sequence, position, checkpoint, settings, seed, outline, observed, cancelled):
        def get_pose(index):
            if index in observed:
                return observed[index]
            if settings[0] == "Saved poses":
                try:
                    pose = sequence.pose(index)
                except (ValueError, OSError):
                    pose = None
            else:
                try:
                    rgb, depth = sequence.rgb(index), sequence.depth(index)
                except (ValueError, OSError):
                    pose = None
                else:
                    region = outline if index == seed else None
                    result, _ = self.infer(checkpoint, settings, rgb, depth, sequence.k, region)
                    pose = np.asarray(result["pose"]) if result["status"] == "ok" else None
            observed[index] = pose
            return pose

        return fill_pose(sequence.ids, position, get_pose, cancelled.is_set), observed

    def poll(self):
        if self.fill_task and self.fill_task[3].done():
            generation, index, cancelled, task = self.fill_task
            self.fill_task = None
            if generation == self.generation:
                try:
                    fill, observed = task.result()
                except Exception:
                    fill, observed = None, {}
                for frame, pose in observed.items():
                    self.observed_poses.setdefault(frame, pose)
                if not cancelled.is_set():
                    self.pose_fills[index] = fill
            self.update_pose()
            self.draw()
        if self.task and self.task[2].done():
            generation, index, task = self.task
            self.task = None
            if generation == self.generation:
                try:
                    self.cache(index, task.result())
                except Exception as error:
                    self.cache(index, ({"status": f"Inference error: {error}", "pose": None}, None))
                    self.stop()
            self.update_pose()
            self.draw()
        if self.extracting and self.extracting[2].done():
            source, destination, task = self.extracting
            self.extracting = None
            try:
                task.result()
            except Exception as error:
                self.error(error)
                self.update_pose()
            else:
                if self.sequence and self.sequence.path == source:
                    self.open_sequence(source, destination, preserve_frame=True)
        self.root.after(45, self.poll)

    def show_status(self, index):
        filled = self.fill_missing.get() and self.pose_fills.get(index) is not None
        if self.mode == "outline" and not filled:
            self.info.set("Click around the base in either pane, then choose Use outline.")
        elif self.mode == "anchor" and not filled:
            self.info.set("Click a visible base point in either pane.")
        elif index in self.entries:
            result, _ = self.entries[index]
            status = result["status"]
            if status == "ok":
                status = f"{result['inliers']} pose inliers  •  {result['median_error_mm']:.1f} mm fit"
            self.info.set(f"{index:06d}  •  {status}")

    def start_outline(self):
        if not self.sequence:
            return
        self.stop()
        self.mode = "outline"
        self.vertices = []
        self.seed_frame = self.current_frame()
        self.outline = None
        self.invalidate()
        self.update_pose()
        self.show_status(self.current_frame())
        self.draw()

    def finish_outline(self):
        if self.mode != "outline" or len(self.vertices) < 3:
            self.info.set("Add at least three points around the base.")
            return
        if self.current_frame() != self.seed_frame:
            self.info.set(f"Return to frame {self.seed_frame:06d} to finish the outline.")
            return
        mask = np.zeros(self.sequence.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(self.vertices, dtype=np.int32)], 1)
        self.outline = mask.astype(bool)
        self.mode = None
        self.invalidate()
        self.update_pose()
        self.draw()

    def start_anchor(self):
        if self.sequence:
            self.stop()
            self.mode = "anchor"
            self.show_status(self.current_frame())

    def clear(self, redraw=True):
        self.anchor = self.anchor_frame = self.seed_frame = self.outline = self.mode = None
        self.vertices = []
        self.anchor_text.set("No anchor selected")
        if redraw:
            self.invalidate()
            self.update_pose()
            self.draw()

    def click(self, pane, event):
        pixel = self.image_pixel(pane, event)
        if pixel is None:
            return
        u, v = pixel
        index = self.current_frame()
        if self.mode == "outline":
            if index != self.seed_frame:
                self.info.set(f"Return to frame {self.seed_frame:06d} to finish the outline.")
                return
            self.vertices.append(pixel)
            self.draw()
        elif self.mode == "anchor":
            pose, mask = self.frame_pose()
            if pose is None:
                self.info.set("Wait for a valid pose before picking an anchor.")
                return
            if self.depth is None or self.depth[v, u] <= 0:
                self.info.set("Choose a pixel with valid metric depth.")
                return
            base = self.base_mask(mask)
            if base is None or not base[v, u]:
                self.info.set("Choose a point inside the base mask. Outline the base in Saved poses mode.")
                return
            camera = pixel_rays(self.sequence.k, np.array(u), np.array(v)) * self.depth[v, u]
            self.anchor = pose[:3, :3].T @ (camera - pose[:3, 3])
            self.anchor_frame = index
            self.mode = None
            self.anchor_text.set(f"Frame {index:06d}  •  " + ", ".join(f"{p * 1000:.1f}" for p in self.anchor) + " mm")
            self.show_status(index)
            self.draw()

    def save_anchor(self):
        if self.anchor is None:
            self.info.set("Select an anchor first.")
            return
        selected = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Anchor JSON", "*.json")],
                                               initialfile="anchor.json", parent=self.root)
        if selected:
            try:
                write_json(Path(selected), {"frame": self.anchor_frame, "pump_root_m": self.anchor.tolist()})
            except OSError as error:
                self.error(error)

    def load_anchor(self):
        if not self.sequence:
            return
        selected = filedialog.askopenfilename(filetypes=[("Anchor JSON", "*.json")], parent=self.root)
        if selected:
            try:
                anchor = json.loads(Path(selected).read_text(encoding="utf-8"))
                point = np.asarray(anchor["pump_root_m"], dtype=float)
                if point.shape != (3,) or not np.isfinite(point).all():
                    raise ValueError("Expected three finite coordinates in meters.")
                self.anchor_frame = int(anchor["frame"])
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.error(error)
                return
            self.anchor = point
            self.anchor_text.set(f"Loaded anchor  •  frame {self.anchor_frame:06d}")
            self.draw()

    def image_pixel(self, pane, event):
        if pane not in self.layout or not self.sequence:
            return None
        x, y, width, height = self.layout[pane]
        if not (x <= event.x < x + width and y <= event.y < y + height):
            return None
        ih, iw = self.sequence.shape
        return int((event.x - x) * iw / width), int((event.y - y) * ih / height)

    def hover(self, pane, event):
        pixel = self.image_pixel(pane, event)
        if pixel is None:
            self.pixel_text.set("")
        else:
            u, v = pixel
            value = self.depth[v, u] if self.depth is not None else 0
            depth_text = f"{value * 1000:.0f} mm" if value > 0 else "Depth unavailable"
            self.pixel_text.set(f"{u}, {v} px  •  {depth_text}")

    def frame_pose(self):
        if not self.sequence or self.current_frame() not in self.entries:
            return None, None
        result, mask = self.entries[self.current_frame()]
        pose = np.asarray(result["pose"]) if result["pose"] is not None else None
        return pose, mask

    def display_pose(self, pose):
        if pose is None and self.sequence is not None and self.fill_missing.get():
            fill = self.pose_fills.get(self.current_frame())
            if fill is not None:
                return fill
        return pose, None

    def update_pose_readout(self, pose, estimate):
        source = "—" if pose is None else (estimate or "measured")
        self.pose_source_text.set(source)
        self.copy_button.configure(state="normal" if pose is not None else "disabled")
        quaternion = display_quaternion(pose[:3, :3]) if pose is not None else [None] * 4
        translation = pose[:3, 3] * 1000 if pose is not None else [None] * 3
        values = [f"{value:+.6f}" if value is not None else "—" for value in quaternion]
        lengths = [f"{value:+.3f}" if value is not None else "—" for value in translation]
        self.pose_text.set(
            f"qw {values[0]:>9}  qx {values[1]:>9}\n"
            f"qy {values[2]:>9}  qz {values[3]:>9}\n"
            f"tx {lengths[0]:>9}  ty {lengths[1]:>9}\n"
            f"tz {lengths[2]:>9}  (mm)"
        )

    def copy_pose(self):
        pose, _ = self.frame_pose()
        pose, estimate = self.display_pose(pose)
        if pose is None:
            return
        values = (*display_quaternion(pose[:3, :3]), *pose[:3, 3])
        fields = [f"{self.current_frame():06d}", *(f"{value:.6f}" for value in values), estimate or "measured"]
        self.root.clipboard_clear()
        self.root.clipboard_append(",".join(fields))

    def base_mask(self, mask):
        if mask is not None:
            height, width = self.sequence.shape
            return mask[np.arange(height) // STRIDE][:, np.arange(width) // STRIDE]
        return self.outline if self.current_frame() == self.seed_frame else None

    def anchor_triad(self, pose):
        if self.anchor is None or pose is None:
            return None
        pixels, depths = project_triad(self.sequence.k, pose, self.anchor, self.axis_length_m)
        if not np.isfinite(pixels[0]).all():
            return None
        u, v = (int(round(value)) for value in pixels[0])
        height, width = self.sequence.shape
        if not (0 <= u < width and 0 <= v < height):
            return None
        occluded = self.depth is not None and 0 < self.depth[v, u] < depths[0] - 0.015
        return pixels, depths, occluded

    def draw_triad(self, image, anchor, image_shape, estimated):
        pixels, depths, occluded = anchor
        height, width = image.shape[:2]
        ih, iw = image_shape
        positions = pixels * [width / iw, height / ih]
        origin = positions[0]
        view = 0, 0, width * AXIS_SCALE, height * AXIS_SCALE
        origin_fixed = tuple(np.rint(origin * AXIS_SCALE).astype(int))
        overlay = image.copy() if occluded or estimated else image
        for axis in np.argsort(-depths[1:]):
            endpoint = positions[axis + 1]
            if not np.isfinite(endpoint).all():
                continue
            endpoint = minimum_axis_tip(origin, endpoint)
            target = tuple(np.rint(np.clip(endpoint * AXIS_SCALE, -10**8, 10**8)).astype(int))
            visible, first, last = cv2.clipLine(view, origin_fixed, target)
            if not visible or first == last:
                continue
            color = AXIS_COLORS[axis]
            if target == last:
                delta = endpoint - origin
                length = np.hypot(*delta)
                for ink, stroke in ((AXIS_OUTLINE, 5), (color, 3)):
                    cv2.arrowedLine(overlay, first, last, ink, stroke, cv2.LINE_AA, AXIS_SHIFT, 9 / length)
                label = "XYZ"[axis]
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 2)
                label_center = endpoint + delta / length * 10
                label_origin = tuple(np.rint(label_center + [-label_size[0] / 2, label_size[1] / 2]).astype(int))
                self.draw_axis_text(overlay, label, label_origin, color)
            else:
                for ink, stroke in ((AXIS_OUTLINE, 5), (color, 3)):
                    cv2.line(overlay, first, last, ink, stroke, cv2.LINE_AA, AXIS_SHIFT)
        cv2.circle(overlay, origin_fixed, 5 * AXIS_SCALE, AXIS_OUTLINE, -1, cv2.LINE_AA, AXIS_SHIFT)
        cv2.circle(overlay, origin_fixed, 4 * AXIS_SCALE, (255, 255, 255), -1, cv2.LINE_AA, AXIS_SHIFT)
        if occluded:
            point = tuple(np.rint(origin + [7, 15]).astype(int))
            self.draw_axis_text(overlay, "hidden", point, (255, 255, 255))
        if overlay is not image:
            cv2.addWeighted(overlay, 0.55, image, 0.45, 0, dst=image)

    @staticmethod
    def draw_axis_text(image, text, origin, color):
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, AXIS_OUTLINE, 4, cv2.LINE_AA)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 2, cv2.LINE_AA)

    def draw(self):
        if not hasattr(self, "depth_canvas"):
            return
        self.layout.clear()
        pose, mask = self.frame_pose()
        pose, estimate = self.display_pose(pose)
        self.update_pose_readout(pose, estimate)
        anchor = self.anchor_triad(pose)
        visible_mask = self.base_mask(mask) if self.sequence and self.show_mask.get() else None
        for key, image in (("rgb", self.rgb), ("depth", self.depth_color)):
            canvas = getattr(self, f"{key}_canvas")
            canvas.delete("all")
            width, height = canvas.winfo_width(), canvas.winfo_height()
            if image is None:
                message = "Open a sequence" if not self.sequence else "Colorized depth unavailable"
                canvas.create_text(width / 2, height / 2, text=message, fill=MUTED, font=("Segoe UI", 12))
                continue
            ih, iw = image.shape[:2]
            ratio = min(width / iw, height / ih)
            w, h = max(1, int(iw * ratio)), max(1, int(ih * ratio))
            x, y = (width - w) // 2, (height - h) // 2
            if visible_mask is not None and key == "rgb":
                image = make_overlay(image, visible_mask)
            scaled = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
            if estimate is not None:
                scaled = cv2.convertScaleAbs(scaled, alpha=0.64)
            if anchor is not None:
                self.draw_triad(scaled, anchor, (ih, iw), estimate is not None)
            ppm = f"P6\n{w} {h}\n255\n".encode("ascii") + scaled.tobytes()
            photo = tk.PhotoImage(data=ppm, format="PPM")
            self.photos[key] = photo
            self.layout[key] = (x, y, w, h)
            canvas.create_image(x, y, image=photo, anchor="nw")
            if self.current_frame() == self.seed_frame and self.vertices:
                xy = [(x + u * w / iw, y + v * h / ih) for u, v in self.vertices]
                if self.outline is not None:
                    xy.append(xy[0])
                if len(xy) > 1:
                    canvas.create_line(*xy, fill=ACCENT, width=2)
                for px, py in xy:
                    canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill=ACCENT, outline=INSET)
            label_y = y + 12
            if estimate is not None:
                canvas.create_text(x + 10, label_y, text=f"Estimated ({estimate})", anchor="nw",
                                   fill=FG, font=("Segoe UI", 10, "bold"))
                label_y += 22
            if self.anchor is not None and anchor is None:
                text = "Anchor out of view" if pose is not None else "Anchor pose unavailable"
                canvas.create_text(x + 10, label_y, text=text, anchor="nw", fill=FG, font=("Segoe UI", 10))
            elif anchor is not None and anchor[2]:
                canvas.create_text(x + 10, label_y, text="Anchor occluded", anchor="nw",
                                   fill="#ffd380", font=("Segoe UI", 10))

    def close(self):
        self.cancel_fill()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def launch(args):
    root = tk.Tk()
    viewer = Viewer(root)
    if args.sequence:
        viewer.open_sequence(args.sequence, args.depth_dir)
    if args.checkpoint:
        viewer.checkpoint = args.checkpoint
        viewer.checkpoint_text.set(args.checkpoint.name)
        viewer.source.set("Neural network")
        viewer.apply_settings(reset=True)
    root.mainloop()
