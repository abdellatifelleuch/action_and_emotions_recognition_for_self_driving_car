"""
viewer3d.py
===========
3-D pose viewer designed to be embedded in a Tkinter window via
FigureCanvasTkAgg.

Design choices for a "professional" look:

  ① Coordinate remap.  MediaPipe pose-world coords have +Y pointing
     down toward the feet; Matplotlib 3-D draws Z as the vertical
     axis. We map  (x, y, z)_world → (x, z, -y)_plot  so the
     skeleton stands upright (head up, feet down).

  ② Sparse skeleton.  We only draw the 14 humanoid bones from
     skeleton.BODY_BONES — no eye/ear/mouth lines, no foot triangles.
     A single line from shoulder midpoint → nose acts as the neck.

  ③ Face mesh as soft dots.  The 478-point FaceMesh would crowd the
     scene if drawn fully; instead we render a thin face-oval outline
     and a few key landmarks.

  ④ Smooth animation.  Coordinates are passed through a One-Euro
     filter elsewhere, so this viewer just draws what it gets.
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("TkAgg")        # required for Tkinter embedding
from matplotlib.figure import Figure

from config import (
    BG_COLOR, ACCENT_COLOR, SECONDARY_COLOR,
    FACE_DOT_COLOR, GRID_COLOR, DIM_TEXT,
)
from skeleton import (
    BODY_BONES, BODY_KEYPOINTS,
    FACE_OUTLINE,
    NOSE, LEFT_SHOULDER, RIGHT_SHOULDER,
)


class Viewer3D:
    """
    Build the figure once; call `update()` every frame with smoothed
    world coords.

        pose_world : ndarray (33, 3) – meters, MediaPipe coord system
        face_world : ndarray (478, 3) or None – same coord system

    `figure` exposes the matplotlib Figure for embedding via
    FigureCanvasTkAgg.
    """

    def __init__(self, figsize=(6.5, 7.0)) -> None:
        self.figure = Figure(figsize=figsize, facecolor=BG_COLOR)
        self.figure.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)

        self.ax = self.figure.add_subplot(111, projection="3d")
        self._style_axes()

        # --- skeleton lines (bones) -----------------------------------------
        self._bone_lines = [
            self.ax.plot([], [], [], linewidth=3.0,
                         color=SECONDARY_COLOR, solid_capstyle="round",
                         alpha=0.95)[0]
            for _ in BODY_BONES
        ]
        # neck line (shoulder midpoint -> nose)
        self._neck_line, = self.ax.plot([], [], [], linewidth=3.0,
                                         color=SECONDARY_COLOR,
                                         solid_capstyle="round", alpha=0.95)

        # --- joint scatter (only the "real" joints, not face dots) ---------
        self._joint_scatter = self.ax.scatter(
            [], [], [], s=42, c=ACCENT_COLOR,
            edgecolors="#0a3a48", linewidths=0.8, depthshade=True,
        )

        # --- face: thin outline + sparse key dots --------------------------
        self._face_outline_line, = self.ax.plot([], [], [], linewidth=1.0,
                                                color=FACE_DOT_COLOR,
                                                alpha=0.45)
        self._face_scatter = self.ax.scatter(
            [], [], [], s=10, c=FACE_DOT_COLOR, alpha=0.7, depthshade=True,
        )

        # ground shadow disc beneath the feet
        self._ground = None
        self._draw_ground()

        # axis limit smoothing
        self._prev_limits = None

        # initial empty view
        self._set_default_limits()

    # ─────────────────────────────────────────────────────────────────
    # styling
    # ─────────────────────────────────────────────────────────────────
    def _style_axes(self) -> None:
        ax = self.ax
        ax.set_facecolor(BG_COLOR)

        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(GRID_COLOR)

        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis._axinfo["grid"]["color"]     = GRID_COLOR
            axis._axinfo["grid"]["linewidth"] = 0.4

        ax.tick_params(colors=DIM_TEXT, labelsize=7, pad=-2)
        ax.set_xlabel("");  ax.set_ylabel("");  ax.set_zlabel("")

        # Front-of-subject view, slightly tilted down
        ax.view_init(elev=8, azim=-86)

    def _draw_ground(self) -> None:
        """Faint horizontal disc at the feet level (Z = -1.0)."""
        theta = np.linspace(0, 2 * np.pi, 80)
        r     = 0.7
        gx    = r * np.cos(theta)
        gy    = r * np.sin(theta)
        gz    = np.full_like(gx, -1.0)
        self._ground, = self.ax.plot(gx, gy, gz, color="#1a1a1a",
                                     linewidth=1.2, alpha=0.9)

    def _set_default_limits(self) -> None:
        self.ax.set_xlim(-1.0, 1.0)
        self.ax.set_ylim(-1.0, 1.0)
        self.ax.set_zlim(-1.0, 1.0)

    # ─────────────────────────────────────────────────────────────────
    # coordinate mapping  (MediaPipe → Matplotlib)
    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _to_plot_coords(world: np.ndarray) -> np.ndarray:
        """
        Remap (x, y, z) MediaPipe-world  →  (X, Y, Z) plot.

        MediaPipe: +Y points DOWN toward the feet.
        Plot:      Z is the vertical axis (head ↑, feet ↓).

        Mapping  X = x          (left/right)
                 Y = z          (depth into screen)
                 Z = -y         (up = positive)
        """
        out = np.empty_like(world)
        out[..., 0] =  world[..., 0]
        out[..., 1] =  world[..., 2]
        out[..., 2] = -world[..., 1]
        return out

    @staticmethod
    def _smooth_limits(prev, cur, alpha=0.10):
        return cur if prev is None else alpha * cur + (1 - alpha) * prev

    def _update_limits(self, points: np.ndarray) -> None:
        """Auto-zoom but keep a 1.6 m cube minimum so the view doesn't pop."""
        if points.size == 0:
            return
        x_min, x_max = points[:, 0].min(), points[:, 0].max()
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        z_min, z_max = points[:, 2].min(), points[:, 2].max()

        cx, cy, cz = (x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2
        r = max(x_max - x_min, y_max - y_min, z_max - z_min, 1.4) / 2.0
        cur = np.array([cx - r, cx + r, cy - r, cy + r, cz - r, cz + r])
        lim = self._smooth_limits(self._prev_limits, cur)
        self._prev_limits = lim
        self.ax.set_xlim(lim[0], lim[1])
        self.ax.set_ylim(lim[2], lim[3])
        self.ax.set_zlim(lim[4], lim[5])

        # keep ground at the bottom of the current view
        if self._ground is not None:
            theta = np.linspace(0, 2 * np.pi, 80)
            gz    = np.full_like(theta, lim[4])
            self._ground.set_data_3d(
                0.7 * np.cos(theta), 0.7 * np.sin(theta), gz,
            )

    # ─────────────────────────────────────────────────────────────────
    # main update
    # ─────────────────────────────────────────────────────────────────
    def update(
        self,
        pose_world: np.ndarray,         # (33, 3)  smoothed
        face_world: np.ndarray | None,  # (478, 3) smoothed, or None
    ) -> None:
        if pose_world is None or pose_world.shape[0] < 33:
            return

        P = self._to_plot_coords(pose_world)        # (33, 3)

        # bones --------------------------------------------------------
        for line, (i, j) in zip(self._bone_lines, BODY_BONES):
            line.set_data_3d(
                [P[i, 0], P[j, 0]],
                [P[i, 1], P[j, 1]],
                [P[i, 2], P[j, 2]],
            )

        # neck = midpoint(shoulders) -> nose
        mid = (P[LEFT_SHOULDER] + P[RIGHT_SHOULDER]) / 2.0
        nose = P[NOSE]
        self._neck_line.set_data_3d(
            [mid[0], nose[0]], [mid[1], nose[1]], [mid[2], nose[2]],
        )

        # joints -------------------------------------------------------
        joints = P[BODY_KEYPOINTS]
        self._joint_scatter._offsets3d = (joints[:, 0], joints[:, 1], joints[:, 2])

        # face ---------------------------------------------------------
        all_points = joints
        if face_world is not None and face_world.shape[0] >= max(FACE_OUTLINE) + 1:
            F = self._to_plot_coords(face_world)
            outline = F[FACE_OUTLINE]
            self._face_outline_line.set_data_3d(
                outline[:, 0], outline[:, 1], outline[:, 2],
            )
            # subset of dots for visual interest (every 8th mesh point)
            dots = F[::24]
            self._face_scatter._offsets3d = (dots[:, 0], dots[:, 1], dots[:, 2])
            all_points = np.vstack([joints, outline])
        else:
            self._face_outline_line.set_data_3d([], [], [])
            self._face_scatter._offsets3d = ([], [], [])

        self._update_limits(all_points)

    # ─────────────────────────────────────────────────────────────────
    # called when no pose is detected for a while
    # ─────────────────────────────────────────────────────────────────
    def clear(self) -> None:
        for line in self._bone_lines:
            line.set_data_3d([], [], [])
        self._neck_line.set_data_3d([], [], [])
        self._joint_scatter._offsets3d = ([], [], [])
        self._face_outline_line.set_data_3d([], [], [])
        self._face_scatter._offsets3d = ([], [], [])
