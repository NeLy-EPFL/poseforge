"""Standalone matplotlib keypoint labeller for 2D fly pose frames.

Built to produce a small, honest, target-domain ground-truth set so that every
keypoint-prediction checkpoint can be scored on the data it will actually be
deployed on (e.g. the real Spotlight frames in ``.../testB``), rather than on a
source-domain validation proxy.

The tool is deliberately self-contained: it imports only ``numpy`` and
``matplotlib`` and does NOT import ``poseforge`` (which would pull in flygym and
other heavy dependencies), so it runs in essentially any conda environment that
has a graphical matplotlib backend.

Keypoint set
------------
The 32 canonical keypoints, in the exact order used by the pose models
(see ``poseforge.neuromechfly.constants.keypoint_segments_canonical``):

    6 legs (LF, LM, LH, RF, RM, RH) x 5 joints (ThC, CTr, FTi, TiTa, Claw)
    + LPedicel, RPedicel

You label the keypoints of each frame strictly in that order. Any keypoint that
is occluded or impossible to place confidently (e.g. a far-side leg joint) is
marked "not visible" with a single keystroke and simply left out of evaluation
later -- it is never guessed.

Controls
--------
    left click            place the current keypoint, advance to the next one
    right click  /  x     mark the current keypoint NOT VISIBLE (occluded), advance
    u  /  backspace       undo the last placed/skipped keypoint
    r                     reset ALL labels on the current frame
    n  /  enter  /  right next frame   (labels autosave on every change)
    b  /  left            previous frame
    c                     toggle the keypoint name labels on/off
    scroll wheel          zoom in/out centred on the cursor
    (toolbar)             the magnifier / pan buttons work too; clicks are
                          ignored while a toolbar tool is active
    q  /  escape          save and quit

Output
------
Two files sharing the ``--output-json`` basename, rewritten on every change:

    <output>.json   human-readable working file; also used to RESUME. Holds the
                    sampled frame order and, per frame, each keypoint's
                    {x, y, visible}. Absent keypoint = not yet reached;
                    visible=false with null coordinates = occluded.
    <output>.npz    arrays for the evaluation script:
                    frame_names (N,), keypoint_names (K,),
                    coordinates (N, K, 2) float  [x=column, y=row], NaN where
                    not placed, and visible (N, K) bool.

Resuming just means pointing ``--output-json`` at an existing file: the same
frame order is reused and you continue at the first unfinished frame.

Example
-------
    python src/poseforge/pose/keypoint_labeller.py \
        --image-dir /Users/stimpfli/Downloads/aymanns2022_multiprior_spotlight_dataset/testB \
        --output-json ./testB_keypoint_labels.json \
        --num-frames 20
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Canonical keypoint definition (kept in sync with
# poseforge.neuromechfly.constants.keypoint_segments_canonical, duplicated here
# only so this labeller stays dependency-free).
# ---------------------------------------------------------------------------
LEGS = [f"{side}{position}" for side in "LR" for position in "FMH"]
LEG_JOINTS = ["ThC", "CTr", "FTi", "TiTa", "Claw"]
KEYPOINT_NAMES = [f"{leg}{joint}" for leg in LEGS for joint in LEG_JOINTS] + [
    "LPedicel",
    "RPedicel",
]

# Colour each keypoint by its kinematic chain, matching the plotting colours in
# the codebase so a labelled frame is easy to read.
LEG_COLORS = {
    "LF": "#0f7399",
    "LM": "#1a8daf",
    "LH": "#75becb",
    "RF": "#ba1e31",
    "RM": "#c9564f",
    "RH": "#d58579",
}
ANTENNA_COLOR = "#327820"


def color_for_keypoint(keypoint_name: str) -> str:
    """Return the plotting colour for a canonical keypoint name."""
    if keypoint_name.endswith("Pedicel"):
        return ANTENNA_COLOR
    return LEG_COLORS[keypoint_name[:2]]


def fly_identifier(frame_filename: str) -> str:
    """Group key for stratified sampling: everything before ``_trial``."""
    return frame_filename.split("_trial")[0]


def sample_frames(
    image_dir: Path, num_frames: int, seed: int, extensions: tuple[str, ...]
) -> list[str]:
    """Pick ``num_frames`` filenames stratified (round-robin) across flies.

    Sampling across the distinct animals rather than uniformly avoids a label
    set dominated by one fly, which would make target-domain model selection
    reflect that one animal instead of the deployment distribution.
    """
    all_frames = sorted(
        path.name
        for path in image_dir.iterdir()
        if path.suffix.lower() in extensions
    )
    if not all_frames:
        raise SystemExit(f"No image files found in {image_dir}")

    groups: dict[str, list[str]] = defaultdict(list)
    for frame in all_frames:
        groups[fly_identifier(frame)].append(frame)

    random_generator = random.Random(seed)
    for frames in groups.values():
        random_generator.shuffle(frames)

    group_keys = sorted(groups.keys())
    selected: list[str] = []
    while len(selected) < num_frames and any(groups[key] for key in group_keys):
        for key in group_keys:
            if groups[key] and len(selected) < num_frames:
                selected.append(groups[key].pop())

    if len(selected) < num_frames:
        print(
            f"Only {len(selected)} frames available "
            f"(requested {num_frames}); labelling all of them."
        )
    return selected


class KeypointLabeller:
    """Interactive, resumable keypoint labeller for a fixed list of frames."""

    def __init__(
        self,
        image_dir: Path,
        frame_order: list[str],
        output_json: Path,
        labels: dict[str, dict[str, dict]],
    ) -> None:
        self.image_dir = image_dir
        self.frame_order = frame_order
        self.output_json = output_json
        self.output_npz = output_json.with_suffix(".npz")
        # labels[frame_name][keypoint_name] = {"x": float|None, "y": float|None,
        #                                       "visible": bool}
        self.labels = labels
        self.show_labels = True

        # Start at the first frame that is not yet fully decided.
        self.frame_index = 0
        for index, frame in enumerate(self.frame_order):
            if self._num_decided(frame) < len(KEYPOINT_NAMES):
                self.frame_index = index
                break
        else:
            self.frame_index = len(self.frame_order) - 1

        self.figure, self.axes = plt.subplots(figsize=(10, 10))
        self.figure.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.08)
        self._image_artist = None
        self._scatter_artist = None
        self._text_artists: list = []

        self._disable_default_keymaps()
        self._connect_events()
        self._load_frame(reset_view=True)

    # -- persisted-state helpers -------------------------------------------
    def _num_decided(self, frame: str) -> int:
        """How many keypoints (placed or occluded) have been decided so far.

        Keypoints are entered strictly in canonical order, so the number of
        decided keypoints is also the index of the next one to label.
        """
        decided = 0
        frame_labels = self.labels.get(frame, {})
        for keypoint_name in KEYPOINT_NAMES:
            if keypoint_name in frame_labels:
                decided += 1
            else:
                break
        return decided

    @property
    def current_frame(self) -> str:
        return self.frame_order[self.frame_index]

    @property
    def pointer(self) -> int:
        return self._num_decided(self.current_frame)

    # -- rendering ----------------------------------------------------------
    def _disable_default_keymaps(self) -> None:
        for key in [
            "keymap.save",
            "keymap.pan",
            "keymap.zoom",
            "keymap.quit",
            "keymap.quit_all",
            "keymap.fullscreen",
            "keymap.home",
            "keymap.back",
            "keymap.forward",
            "keymap.grid",
            "keymap.grid_minor",
            "keymap.yscale",
            "keymap.xscale",
        ]:
            matplotlib.rcParams[key] = []

    def _connect_events(self) -> None:
        canvas = self.figure.canvas
        canvas.mpl_connect("button_press_event", self._on_click)
        canvas.mpl_connect("key_press_event", self._on_key)
        canvas.mpl_connect("scroll_event", self._on_scroll)
        canvas.mpl_connect("close_event", lambda event: self._save())

    def _load_frame(self, reset_view: bool) -> None:
        image_path = self.image_dir / self.current_frame
        image = plt.imread(image_path)
        self.axes.cla()
        self._image_artist = self.axes.imshow(image, cmap="gray")
        self._scatter_artist = None
        self._text_artists = []
        if reset_view:
            self.axes.set_xlim(0, image.shape[1])
            self.axes.set_ylim(image.shape[0], 0)
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        self._redraw_points()

    def _redraw_points(self) -> None:
        # Remove previous point artists without touching the image or the zoom.
        if self._scatter_artist is not None:
            self._scatter_artist.remove()
            self._scatter_artist = None
        for text in self._text_artists:
            text.remove()
        self._text_artists = []

        frame_labels = self.labels.get(self.current_frame, {})
        xs, ys, colors = [], [], []
        for keypoint_name in KEYPOINT_NAMES:
            record = frame_labels.get(keypoint_name)
            if record is None or not record["visible"]:
                continue
            xs.append(record["x"])
            ys.append(record["y"])
            colors.append(color_for_keypoint(keypoint_name))
            if self.show_labels:
                self._text_artists.append(
                    self.axes.annotate(
                        keypoint_name,
                        (record["x"], record["y"]),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=7,
                        color=color_for_keypoint(keypoint_name),
                        weight="bold",
                    )
                )
        if xs:
            self._scatter_artist = self.axes.scatter(
                xs, ys, c=colors, s=40, marker="+", linewidths=1.5
            )

        self._update_title()
        self.figure.canvas.draw_idle()

    def _update_title(self) -> None:
        frame_labels = self.labels.get(self.current_frame, {})
        placed = sum(
            1 for record in frame_labels.values() if record["visible"]
        )
        occluded = sum(
            1 for record in frame_labels.values() if not record["visible"]
        )
        remaining = len(KEYPOINT_NAMES) - self.pointer
        header = (
            f"[frame {self.frame_index + 1}/{len(self.frame_order)}]  "
            f"{self.current_frame}"
        )
        if remaining == 0:
            status = (
                f"FRAME COMPLETE  (placed {placed}, occluded {occluded})  "
                f"-- press  n  for next"
            )
            title_color = "black"
        else:
            next_keypoint = KEYPOINT_NAMES[self.pointer]
            status = (
                f"next: {next_keypoint}   "
                f"(placed {placed}, occluded {occluded}, remaining {remaining})"
                f"   left-click place  |  right-click / x occlude"
            )
            title_color = color_for_keypoint(next_keypoint)
        self.axes.set_title(f"{header}\n{status}", color=title_color, fontsize=11)

    # -- editing actions ----------------------------------------------------
    def _set_keypoint(self, x: float | None, y: float | None, visible: bool) -> None:
        if self.pointer >= len(KEYPOINT_NAMES):
            return  # frame already complete
        keypoint_name = KEYPOINT_NAMES[self.pointer]
        self.labels.setdefault(self.current_frame, {})[keypoint_name] = {
            "x": x,
            "y": y,
            "visible": visible,
        }
        self._save()
        self._redraw_points()

    def _undo(self) -> None:
        if self.pointer == 0:
            return
        keypoint_name = KEYPOINT_NAMES[self.pointer - 1]
        self.labels.get(self.current_frame, {}).pop(keypoint_name, None)
        self._save()
        self._redraw_points()

    def _reset_frame(self) -> None:
        self.labels[self.current_frame] = {}
        self._save()
        self._redraw_points()

    def _change_frame(self, delta: int) -> None:
        new_index = self.frame_index + delta
        if 0 <= new_index < len(self.frame_order):
            self.frame_index = new_index
            self._load_frame(reset_view=True)

    # -- event callbacks ----------------------------------------------------
    def _toolbar_active(self) -> bool:
        toolbar = self.figure.canvas.toolbar
        return toolbar is not None and getattr(toolbar, "mode", "") != ""

    def _on_click(self, event) -> None:
        if event.inaxes != self.axes or self._toolbar_active():
            return
        if event.xdata is None or event.ydata is None:
            return
        if event.button == 1:  # left click: place
            self._set_keypoint(float(event.xdata), float(event.ydata), visible=True)
        elif event.button == 3:  # right click: occlude
            self._set_keypoint(None, None, visible=False)

    def _on_key(self, event) -> None:
        key = event.key
        if key in ("u", "backspace"):
            self._undo()
        elif key == "x":
            self._set_keypoint(None, None, visible=False)
        elif key == "r":
            self._reset_frame()
        elif key in ("n", "enter", "right"):
            self._change_frame(+1)
        elif key in ("b", "left"):
            self._change_frame(-1)
        elif key == "c":
            self.show_labels = not self.show_labels
            self._redraw_points()
        elif key in ("q", "escape"):
            self._save()
            plt.close(self.figure)

    def _on_scroll(self, event) -> None:
        if event.inaxes != self.axes:
            return
        base_scale = 1.2
        scale = 1 / base_scale if event.button == "up" else base_scale
        x_min, x_max = self.axes.get_xlim()
        y_min, y_max = self.axes.get_ylim()
        x_data, y_data = event.xdata, event.ydata
        new_width = (x_max - x_min) * scale
        new_height = (y_max - y_min) * scale
        relative_x = (x_max - x_data) / (x_max - x_min)
        relative_y = (y_max - y_data) / (y_max - y_min)
        self.axes.set_xlim(
            x_data - new_width * (1 - relative_x), x_data + new_width * relative_x
        )
        self.axes.set_ylim(
            y_data - new_height * (1 - relative_y), y_data + new_height * relative_y
        )
        self.figure.canvas.draw_idle()

    # -- saving -------------------------------------------------------------
    def _save(self) -> None:
        payload = {
            "image_dir": str(self.image_dir),
            "keypoint_names": KEYPOINT_NAMES,
            "frame_order": self.frame_order,
            "frames": self.labels,
        }
        temporary_path = self.output_json.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(payload, indent=2))
        temporary_path.replace(self.output_json)
        self._save_npz()

    def _save_npz(self) -> None:
        num_frames = len(self.frame_order)
        num_keypoints = len(KEYPOINT_NAMES)
        coordinates = np.full((num_frames, num_keypoints, 2), np.nan, dtype=float)
        visible = np.zeros((num_frames, num_keypoints), dtype=bool)
        for frame_index, frame in enumerate(self.frame_order):
            frame_labels = self.labels.get(frame, {})
            for keypoint_index, keypoint_name in enumerate(KEYPOINT_NAMES):
                record = frame_labels.get(keypoint_name)
                if record is not None and record["visible"]:
                    coordinates[frame_index, keypoint_index] = (
                        record["x"],
                        record["y"],
                    )
                    visible[frame_index, keypoint_index] = True
        np.savez(
            self.output_npz,
            frame_names=np.array(self.frame_order),
            keypoint_names=np.array(KEYPOINT_NAMES),
            coordinates=coordinates,
            visible=visible,
        )

    def run(self) -> None:
        print(__doc__.split("Controls")[1].split("Output")[0])
        plt.show()
        self._save()
        decided_frames = sum(
            1
            for frame in self.frame_order
            if self._num_decided(frame) == len(KEYPOINT_NAMES)
        )
        print(
            f"Saved {self.output_json} and {self.output_npz}  "
            f"({decided_frames}/{len(self.frame_order)} frames fully labelled)."
        )


def load_or_initialise(
    image_dir: Path,
    output_json: Path,
    num_frames: int,
    seed: int,
    extensions: tuple[str, ...],
) -> tuple[list[str], dict[str, dict[str, dict]]]:
    """Resume from an existing JSON if present, else sample a fresh frame set."""
    if output_json.exists():
        payload = json.loads(output_json.read_text())
        saved_image_dir = payload.get("image_dir")
        if saved_image_dir and Path(saved_image_dir) != image_dir:
            print(
                f"Note: resuming with the frame set saved in {output_json} "
                f"(image_dir there is {saved_image_dir})."
            )
        print(
            f"Resuming from {output_json} "
            f"({len(payload['frame_order'])} frames)."
        )
        return payload["frame_order"], payload.get("frames", {})

    frame_order = sample_frames(image_dir, num_frames, seed, extensions)
    return frame_order, {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Directory of frames to label (e.g. the testB folder).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("./testB_keypoint_labels.json"),
        help="Working/label file; also used to resume. A sibling .npz is "
        "written alongside it for the evaluation script.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=20,
        help="Number of frames to sample (ignored when resuming).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for the stratified frame sampling.",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".jpg", ".jpeg", ".png", ".tif", ".tiff"],
        help="Image file extensions to consider in --image-dir.",
    )
    arguments = parser.parse_args()

    image_dir = arguments.image_dir.expanduser().resolve()
    output_json = arguments.output_json.expanduser().resolve()
    extensions = tuple(extension.lower() for extension in arguments.extensions)

    backend = matplotlib.get_backend().lower()
    if "agg" in backend and "qtagg" not in backend and "tkagg" not in backend:
        print(
            f"Warning: matplotlib is using a non-interactive backend "
            f"('{matplotlib.get_backend()}'); the window may not open. "
            f"Try a GUI backend, e.g. run with  MPLBACKEND=MacOSX  (macOS) "
            f"or  MPLBACKEND=QtAgg / TkAgg."
        )

    frame_order, labels = load_or_initialise(
        image_dir, output_json, arguments.num_frames, arguments.seed, extensions
    )
    labeller = KeypointLabeller(image_dir, frame_order, output_json, labels)
    labeller.run()


if __name__ == "__main__":
    main()
