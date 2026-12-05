"""Chessboard, capture trays, 32 chess pieces, and dual SO-101 MuJoCo scene builder.

Provides:
- Workspace-matched 8x8 chessboard geometry (0.029 m squares -> 0.232 m playing area)
  with seamless surface collision, alternating light/dark squares, crisp rank/file
  border markings, and two off-board capture trays on the +y and -y sides.
- All 32 chess pieces (16 White, 16 Black) with low-CoM wide bases, uniform
  parallel-jaw grasp necks (~0.0132-0.0150 m diameter), high-friction contacts, and
  distinct recognizable silhouettes.
- Dual SO-101 arm assembly via ``mujoco.MjSpec`` with ``white_`` and ``black_``
  prefixes and zero name collisions.
- Algebraic square <-> world coordinate utilities and ``BoardStateTracker`` backed
  by ``python-chess`` and MuJoCo ``data.qpos``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from so101_nexus.config import PhysicsConfig

# ---------------------------------------------------------------------------
# Workspace & Geometry Constants
# ---------------------------------------------------------------------------

SQUARE_SIZE: float = 0.029  # 8 * 0.029 = 0.232 m playing area
BOARD_BORDER: float = 0.014  # outer half-size = 0.116 + 0.014 = 0.130 m
BOARD_HALF_PLAYING: float = 4.0 * SQUARE_SIZE  # 0.116 m
BOARD_HALF_OUTER: float = BOARD_HALF_PLAYING + BOARD_BORDER  # 0.130 m
BOARD_TOP_Z: float = 0.012

# Capture trays on +y (captured Black pieces) and -y (captured White pieces)
CAPTURE_TRAY_CENTER_Y: float = 0.165
CAPTURE_TRAY_INNER_HALF_X: float = 0.088
CAPTURE_TRAY_INNER_HALF_Y: float = 0.026
CAPTURE_TRAY_WALL_THICKNESS: float = 0.004
CAPTURE_TRAY_FLOOR_Z: float = 0.006
CAPTURE_TRAY_WALL_HEIGHT: float = 0.006

# Dual SO-101 arm base poses (facing each other across the board)
WHITE_ARM_POS: tuple[float, float, float] = (-0.25, 0.0, 0.0)
WHITE_ARM_QUAT: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
BLACK_ARM_POS: tuple[float, float, float] = (0.25, 0.0, 0.0)
BLACK_ARM_QUAT: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # 180 deg around Z

FILES: tuple[str, ...] = ("a", "b", "c", "d", "e", "f", "g", "h")
RANKS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8")
ALL_SQUARES: tuple[str, ...] = tuple(f"{f}{r}" for r in RANKS for f in FILES)

# Visual palette
_LIGHT_SQUARE_RGBA = (0.92, 0.87, 0.76, 1.0)
_DARK_SQUARE_RGBA = (0.36, 0.23, 0.14, 1.0)
_BOARD_WOOD_RGBA = (0.22, 0.13, 0.08, 1.0)
_TRAY_FELT_RGBA = (0.16, 0.28, 0.20, 1.0)
_TRAY_RIM_RGBA = (0.22, 0.13, 0.08, 1.0)

_WHITE_PIECE_RGBA = (0.94, 0.91, 0.83, 1.0)
_WHITE_ACCENT_RGBA = (0.81, 0.75, 0.63, 1.0)
_BLACK_PIECE_RGBA = (0.14, 0.14, 0.17, 1.0)
_BLACK_ACCENT_RGBA = (0.27, 0.27, 0.32, 1.0)

_GROUND_RGBA = (0.86, 0.86, 0.84, 1.0)

_ASSET_CACHE_DIR = Path(__file__).resolve().parent / ".chess_generated_assets"


# ---------------------------------------------------------------------------
# Coordinate Utilities
# ---------------------------------------------------------------------------


def square_to_world(square: str, z_offset: float = 0.0) -> np.ndarray:
    """Map algebraic chess square (``"a1"``..``"h8"``) to world ``[x, y, z]``.

    Convention (White at ``-x`` facing ``+x``):
    - Rank ``1`` -> ``8`` increases along ``+x``.
    - File ``a`` -> ``h`` runs from White's left (``+y``) to White's right (``-y``).
    """
    if len(square) != 2 or square[0] not in FILES or square[1] not in RANKS:
        raise ValueError(f"Invalid algebraic square {square!r}")
    file_idx = ord(square[0]) - ord("a")
    rank_idx = int(square[1]) - 1
    x = (rank_idx - 3.5) * SQUARE_SIZE
    y = (3.5 - file_idx) * SQUARE_SIZE
    return np.array([x, y, BOARD_TOP_Z + z_offset], dtype=np.float64)


def world_to_square(
    pos: Sequence[float],
    *,
    max_dist: float = SQUARE_SIZE * 0.65,
    min_z: float = BOARD_TOP_Z - 0.010,
) -> str | None:
    """Map world ``(x, y[, z])`` to nearest algebraic square or ``None`` if off-board."""
    x = float(pos[0])
    y = float(pos[1])
    if len(pos) >= 3 and float(pos[2]) < min_z:
        return None
    if abs(x) > BOARD_HALF_PLAYING + SQUARE_SIZE * 0.25:
        return None
    if abs(y) > BOARD_HALF_PLAYING + SQUARE_SIZE * 0.25:
        return None

    rank_f = x / SQUARE_SIZE + 3.5
    file_f = 3.5 - y / SQUARE_SIZE
    rank_idx = int(round(rank_f))
    file_idx = int(round(file_f))
    if not (0 <= rank_idx < 8 and 0 <= file_idx < 8):
        return None
    sq = f"{FILES[file_idx]}{RANKS[rank_idx]}"
    center = square_to_world(sq)
    if float(np.hypot(x - center[0], y - center[1])) > max_dist:
        return None
    return sq


def capture_slot_world(captured_color: str, slot_idx: int, z_offset: float = 0.0) -> np.ndarray:
    """Return world ``[x, y, z]`` for slot ``slot_idx`` (0..15) in the capture tray.

    Captured Black pieces go to the ``+y`` tray; captured White pieces go to the ``-y`` tray.
    """
    if captured_color not in ("white", "black"):
        raise ValueError(f"captured_color must be 'white' or 'black', got {captured_color!r}")
    if not (0 <= slot_idx < 16):
        raise ValueError(f"slot_idx must be in 0..15, got {slot_idx}")

    row = slot_idx // 8  # 0 (inner), 1 (outer)
    col = slot_idx % 8
    x_cols = np.linspace(-0.0735, 0.0735, 8)
    # Order from the capturing arm's closer side first for shortest reach
    if captured_color == "black":
        # Captured by White (-x): fill left-to-right (-x -> +x)
        x = float(x_cols[col])
        y = CAPTURE_TRAY_CENTER_Y + (-0.012 if row == 0 else 0.012)
    else:
        # Captured by Black (+x): fill right-to-left (+x -> -x)
        x = float(x_cols[7 - col])
        y = -CAPTURE_TRAY_CENTER_Y + (0.012 if row == 0 else -0.012)
    return np.array([x, y, CAPTURE_TRAY_FLOOR_Z + z_offset], dtype=np.float64)


# ---------------------------------------------------------------------------
# Piece Specifications & Geometries
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PieceDimensions:
    piece_type: str  # "P", "N", "B", "R", "Q", "K"
    name: str
    mass: float
    base_radius: float
    base_height: float
    neck_radius: float
    neck_bottom_z: float
    neck_top_z: float
    grasp_z_local: float
    total_height: float


PIECE_DIMENSIONS: dict[str, PieceDimensions] = {
    "P": PieceDimensions("P", "pawn", 0.016, 0.0092, 0.0050, 0.0066, 0.0050, 0.0240, 0.0175, 0.0360),
    "R": PieceDimensions("R", "rook", 0.022, 0.0098, 0.0050, 0.0070, 0.0050, 0.0310, 0.0190, 0.0420),
    "N": PieceDimensions("N", "knight", 0.023, 0.0098, 0.0050, 0.0070, 0.0050, 0.0260, 0.0180, 0.0450),
    "B": PieceDimensions("B", "bishop", 0.022, 0.0096, 0.0050, 0.0068, 0.0050, 0.0290, 0.0190, 0.0470),
    "Q": PieceDimensions("Q", "queen", 0.027, 0.0102, 0.0060, 0.0074, 0.0060, 0.0340, 0.0210, 0.0520),
    "K": PieceDimensions("K", "king", 0.030, 0.0104, 0.0060, 0.0075, 0.0060, 0.0360, 0.0220, 0.0560),
}


@dataclass(frozen=True)
class ChessPieceSpec:
    name: str
    color: str  # "white" | "black"
    piece_type: str  # "P" | "N" | "B" | "R" | "Q" | "K"
    start_square: str
    dims: PieceDimensions

    @property
    def joint_name(self) -> str:
        return f"{self.name}_joint"

    @property
    def chess_symbol(self) -> str:
        return self.piece_type if self.color == "white" else self.piece_type.lower()


def default_piece_specs() -> list[ChessPieceSpec]:
    """Return the 32 starting chess piece specifications in deterministic order."""
    specs: list[ChessPieceSpec] = []
    back_rank_layout = (
        ("a", "R", "rook_a"),
        ("b", "N", "knight_b"),
        ("c", "B", "bishop_c"),
        ("d", "Q", "queen"),
        ("e", "K", "king"),
        ("f", "B", "bishop_f"),
        ("g", "N", "knight_g"),
        ("h", "R", "rook_h"),
    )
    for color, back_rank, pawn_rank in (("white", "1", "2"), ("black", "8", "7")):
        for file_char, ptype, suffix in back_rank_layout:
            specs.append(
                ChessPieceSpec(
                    name=f"{color}_{suffix}",
                    color=color,
                    piece_type=ptype,
                    start_square=f"{file_char}{back_rank}",
                    dims=PIECE_DIMENSIONS[ptype],
                )
            )
        for file_char in FILES:
            specs.append(
                ChessPieceSpec(
                    name=f"{color}_pawn_{file_char}",
                    color=color,
                    piece_type="P",
                    start_square=f"{file_char}{pawn_rank}",
                    dims=PIECE_DIMENSIONS["P"],
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Procedural Border Label Textures (a-h, 1-8)
# ---------------------------------------------------------------------------


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _ensure_border_textures() -> dict[str, Path]:
    """Generate crisp PNG textures for the four chessboard rank/file borders."""
    _ASSET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    bg = tuple(int(c * 255) for c in _BOARD_WOOD_RGBA[:3]) + (255,)
    fg = (238, 224, 190, 255)
    font = _load_font(42)

    # Strip aspect matches 0.232 m x 0.014 m -> 1024 x 64 px
    w, h = 1024, 64
    configs = (
        ("file_rank1", list(FILES), False),  # left(+y='a') to right(-y='h') viewed from White (-x)
        ("file_rank8", list(reversed(FILES)), True),  # upright for Black (+x)
        ("rank_a", list(RANKS), False),  # rank 1 (-x) to rank 8 (+x) along +y edge
        ("rank_h", list(reversed(RANKS)), True),
    )

    # Note: In world coordinates, box top face UV:
    # For box aligned with world axes (no rotation):
    #   +u corresponds to +x, +v corresponds to -y (image top=0 is +y, bottom=h is -y in MuJoCo PNG).
    # Let's draw strips in canonical orientation and rotate geoms cleanly so text reads upright!
    # Actually even simpler: generate one canonical "a..h" horizontal strip (a on left, h on right)
    # and one canonical "1..8" horizontal strip (1 on left, 8 on right), and orient each border
    # geom with euler z so UV +X points along the desired reading direction!
    for key, labels in (("files", list(FILES)), ("ranks", list(RANKS))):
        out_path = _ASSET_CACHE_DIR / f"border_{key}.png"
        if not out_path.exists():
            img = Image.new("RGBA", (w, h), bg)
            draw = ImageDraw.Draw(img)
            cell_w = w / len(labels)
            for idx, ch in enumerate(labels):
                cx = (idx + 0.5) * cell_w
                cy = h * 0.5
                bbox = draw.textbbox((0, 0), ch, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                draw.text((cx - tw / 2.0, cy - th / 2.0 - bbox[1] * 0.35), ch, fill=fg, font=font)
            img.save(out_path)
        paths[key] = out_path

    # Re-create with exact check in case stale; keep unused vars clean
    _ = configs
    return paths


# ---------------------------------------------------------------------------
# MjSpec Scene Builder
# ---------------------------------------------------------------------------


def _add_piece_body(worldbody: Any, spec: ChessPieceSpec) -> None:
    """Add one freejoint chess piece body with low CoM and graspable neck to ``worldbody``."""
    d = spec.dims
    pos = square_to_world(spec.start_square, z_offset=0.0002)
    # White pieces face +x (default), Black pieces rotated 180 deg around Z to face -x
    quat = (1.0, 0.0, 0.0, 0.0) if spec.color == "white" else (0.0, 0.0, 0.0, 1.0)
    rgba = _WHITE_PIECE_RGBA if spec.color == "white" else _BLACK_PIECE_RGBA
    accent_rgba = _WHITE_ACCENT_RGBA if spec.color == "white" else _BLACK_ACCENT_RGBA

    body = worldbody.add_body(name=spec.name, pos=pos.tolist(), quat=list(quat))
    jnt = body.add_joint(name=spec.joint_name, type=mujoco.mjtJoint.mjJNT_FREE)
    _ = jnt

    contact_kwargs = dict(
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[1.2, 0.05, 0.001],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.999, 0.001, 0.5, 2.0],
    )

    # 1. Heavy wide base (65% mass -> very low CoM)
    body.add_geom(
        name=f"{spec.name}_base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, d.base_height * 0.5],
        size=[d.base_radius, d.base_height * 0.5, 0.0],
        mass=d.mass * 0.65,
        rgba=list(rgba),
        **contact_kwargs,
    )

    # 2. Parallel-jaw grasp neck cylinder (25% mass)
    neck_h = d.neck_top_z - d.neck_bottom_z
    neck_cz = 0.5 * (d.neck_bottom_z + d.neck_top_z)
    body.add_geom(
        name=f"{spec.name}_neck",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, neck_cz],
        size=[d.neck_radius, neck_h * 0.5, 0.0],
        mass=d.mass * 0.25,
        rgba=list(rgba),
        **contact_kwargs,
    )

    # 3. Recognizable top silhouette (10% mass)
    top_mass = d.mass * 0.10
    p = spec.piece_type

    if p == "P":
        # Collar + spherical head
        body.add_geom(
            name=f"{spec.name}_collar",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0248],
            size=[0.0080, 0.0010, 0.0],
            mass=top_mass * 0.3,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        body.add_geom(
            name=f"{spec.name}_head",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, 0.0298],
            size=[0.0062, 0.0, 0.0],
            mass=top_mass * 0.7,
            rgba=list(rgba),
            **contact_kwargs,
        )

    elif p == "R":
        # Turret rim + 4 crenellation merlons
        body.add_geom(
            name=f"{spec.name}_turret",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0340],
            size=[0.0086, 0.0030, 0.0],
            mass=top_mass * 0.7,
            rgba=list(rgba),
            **contact_kwargs,
        )
        body.add_geom(
            name=f"{spec.name}_rim_accent",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0312],
            size=[0.0088, 0.0008, 0.0],
            mass=0.0,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        for idx, (mx, my) in enumerate(((0.0062, 0.0), (-0.0062, 0.0), (0.0, 0.0062), (0.0, -0.0062))):
            body.add_geom(
                name=f"{spec.name}_merlon_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[mx, my, 0.0395],
                size=[0.0020, 0.0020, 0.0025],
                mass=top_mass * 0.075,
                rgba=list(rgba),
                contype=0,
                conaffinity=0,
            )

    elif p == "N":
        # Angled horse neck + forward-projecting snout + mane + ears
        body.add_geom(
            name=f"{spec.name}_horse_neck",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-0.0010, 0.0, 0.0320],
            size=[0.0052, 0.0046, 0.0065],
            quat=[0.9848, 0.0, 0.1736, 0.0],  # slight forward lean (+20 deg around Y)
            mass=top_mass * 0.6,
            rgba=list(rgba),
            **contact_kwargs,
        )
        body.add_geom(
            name=f"{spec.name}_snout",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0042, 0.0, 0.0365],
            size=[0.0052, 0.0036, 0.0032],
            quat=[0.9848, 0.0, 0.1736, 0.0],
            mass=top_mass * 0.4,
            rgba=list(rgba),
            contype=0,
            conaffinity=0,
        )
        body.add_geom(
            name=f"{spec.name}_mane",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-0.0050, 0.0, 0.0330],
            size=[0.0018, 0.0022, 0.0072],
            mass=0.0,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        for idx, ey in enumerate((-0.0024, 0.0024)):
            body.add_geom(
                name=f"{spec.name}_ear_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[-0.0015, ey, 0.0425],
                size=[0.0016, 0.0012, 0.0025],
                mass=0.0,
                rgba=list(rgba),
                contype=0,
                conaffinity=0,
            )

    elif p == "B":
        # Collar + elongated mitre ellipsoid + top finial
        body.add_geom(
            name=f"{spec.name}_collar",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0302],
            size=[0.0082, 0.0012, 0.0],
            mass=top_mass * 0.2,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        body.add_geom(
            name=f"{spec.name}_mitre",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[0.0, 0.0, 0.0378],
            size=[0.0066, 0.0066, 0.0072],
            mass=top_mass * 0.8,
            rgba=list(rgba),
            **contact_kwargs,
        )
        body.add_geom(
            name=f"{spec.name}_finial",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, 0.0454],
            size=[0.0020, 0.0, 0.0],
            mass=0.0,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )

    elif p == "Q":
        # Collar + crown cup + 6 rim pearls + central dome
        body.add_geom(
            name=f"{spec.name}_collar",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0355],
            size=[0.0092, 0.0015, 0.0],
            mass=top_mass * 0.2,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        body.add_geom(
            name=f"{spec.name}_crown",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0420],
            size=[0.0082, 0.0050, 0.0],
            mass=top_mass * 0.8,
            rgba=list(rgba),
            **contact_kwargs,
        )
        body.add_geom(
            name=f"{spec.name}_dome",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, 0.0480],
            size=[0.0042, 0.0, 0.0],
            mass=0.0,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        for idx in range(6):
            ang = idx * (np.pi / 3.0)
            body.add_geom(
                name=f"{spec.name}_pearl_{idx}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.0072 * float(np.cos(ang)), 0.0072 * float(np.sin(ang)), 0.0492],
                size=[0.0016, 0.0, 0.0],
                mass=0.0,
                rgba=list(rgba),
                contype=0,
                conaffinity=0,
            )

    elif p == "K":
        # Wide collar + crown + crisp 3D cross
        body.add_geom(
            name=f"{spec.name}_collar",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0375],
            size=[0.0094, 0.0015, 0.0],
            mass=top_mass * 0.2,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        body.add_geom(
            name=f"{spec.name}_crown",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.0430],
            size=[0.0084, 0.0040, 0.0],
            mass=top_mass * 0.7,
            rgba=list(rgba),
            **contact_kwargs,
        )
        body.add_geom(
            name=f"{spec.name}_cross_v",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.0515],
            size=[0.0018, 0.0018, 0.0045],
            mass=top_mass * 0.05,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )
        body.add_geom(
            name=f"{spec.name}_cross_h",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.0525],
            size=[0.0018, 0.0042, 0.0015],
            mass=top_mass * 0.05,
            rgba=list(accent_rgba),
            contype=0,
            conaffinity=0,
        )


def _add_chessboard_and_trays(spec: Any, border_textures: dict[str, Path]) -> None:
    """Add chessboard base, 64 square visuals, labeled borders, and +/-y capture trays."""
    wb = spec.worldbody

    # Register border textures & materials
    for key, png_path in border_textures.items():
        tex = spec.add_texture(
            name=f"border_{key}_tex",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(png_path),
        )
        _ = tex
        spec.add_material(
            name=f"border_{key}_mat",
            textures=["", f"border_{key}_tex"],
            texuniform=False,
            rgba=[1.0, 1.0, 1.0, 1.0],
        )

    board = wb.add_body(name="chessboard", pos=[0.0, 0.0, 0.0])

    # Seamless collision slab for the entire board surface (prevents tile seam catches)
    board.add_geom(
        name="chessboard_surface_coll",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, BOARD_TOP_Z * 0.5],
        size=[BOARD_HALF_OUTER, BOARD_HALF_OUTER, BOARD_TOP_Z * 0.5],
        rgba=list(_BOARD_WOOD_RGBA),
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[0.85, 0.05, 0.001],
        solref=[0.008, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )

    # 64 visual squares flush at BOARD_TOP_Z
    sq_half = SQUARE_SIZE * 0.5
    for r_idx, r_char in enumerate(RANKS):
        for f_idx, f_char in enumerate(FILES):
            sq_name = f"{f_char}{r_char}"
            center = square_to_world(sq_name)
            is_light = (f_idx + r_idx) % 2 == 1
            rgba = _LIGHT_SQUARE_RGBA if is_light else _DARK_SQUARE_RGBA
            board.add_geom(
                name=f"sq_{sq_name}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[float(center[0]), float(center[1]), BOARD_TOP_Z - 0.0004],
                size=[sq_half, sq_half, 0.00045],
                rgba=list(rgba),
                contype=0,
                conaffinity=0,
            )

    # Labeled border strips:
    # UV on top face of an unrotated box: +u -> +x, +v -> -y (image top=0 is +y).
    # For White (-x looking +x), files 'a'..'h' go from +y to -y -> rotate -90 deg around Z!
    # Check rotation -90 deg around Z: local +X -> world -Y (a at +y -> h at -y). Upright!
    border_center_offset = BOARD_HALF_PLAYING + BOARD_BORDER * 0.5
    strip_half_len = BOARD_HALF_PLAYING
    strip_half_w = BOARD_BORDER * 0.48
    strip_z = BOARD_TOP_Z - 0.00035

    # Rank 1 side (-x): readable from White (-x) -> 'a' on +y, 'h' on -y -> rot_z = -90 deg
    board.add_geom(
        name="border_files_white",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-border_center_offset, 0.0, strip_z],
        size=[strip_half_len, strip_half_w, 0.00045],
        quat=[0.7071068, 0.0, 0.0, -0.7071068],
        material="border_files_mat",
        contype=0,
        conaffinity=0,
    )
    # Rank 8 side (+x): readable from Black (+x) -> 'h' on -y (Black's left), 'a' on +y (Black's right) -> rot_z = +90 deg
    board.add_geom(
        name="border_files_black",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[border_center_offset, 0.0, strip_z],
        size=[strip_half_len, strip_half_w, 0.00045],
        quat=[0.7071068, 0.0, 0.0, 0.7071068],
        material="border_files_mat",
        contype=0,
        conaffinity=0,
    )
    # File 'a' side (+y): ranks 1 (-x) -> 8 (+x), upright facing from +y inward or outward -> unrotated!
    board.add_geom(
        name="border_ranks_a",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, border_center_offset, strip_z],
        size=[strip_half_len, strip_half_w, 0.00045],
        quat=[1.0, 0.0, 0.0, 0.0],
        material="border_ranks_mat",
        contype=0,
        conaffinity=0,
    )
    # File 'h' side (-y): ranks 1 (-x) -> 8 (+x)
    board.add_geom(
        name="border_ranks_h",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -border_center_offset, strip_z],
        size=[strip_half_len, strip_half_w, 0.00045],
        quat=[1.0, 0.0, 0.0, 0.0],
        material="border_ranks_mat",
        contype=0,
        conaffinity=0,
    )

    # Two capture trays on +y (captured Black pieces) and -y (captured White pieces)
    tray_common = dict(
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[0.9, 0.05, 0.001],
        solref=[0.008, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    outer_hx = CAPTURE_TRAY_INNER_HALF_X + CAPTURE_TRAY_WALL_THICKNESS
    outer_hy = CAPTURE_TRAY_INNER_HALF_Y + CAPTURE_TRAY_WALL_THICKNESS
    floor_hz = CAPTURE_TRAY_FLOOR_Z * 0.5
    wall_hz = CAPTURE_TRAY_WALL_HEIGHT * 0.5
    wall_cz = CAPTURE_TRAY_FLOOR_Z + wall_hz
    wt_half = CAPTURE_TRAY_WALL_THICKNESS * 0.5

    for tray_name, cy in (("capture_tray_py", CAPTURE_TRAY_CENTER_Y), ("capture_tray_ny", -CAPTURE_TRAY_CENTER_Y)):
        tray = wb.add_body(name=tray_name, pos=[0.0, cy, 0.0])
        tray.add_geom(
            name=f"{tray_name}_floor",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, floor_hz],
            size=[outer_hx, outer_hy, floor_hz],
            rgba=list(_TRAY_FELT_RGBA),
            **tray_common,
        )
        # Walls along +/-x and +/-y
        tray.add_geom(
            name=f"{tray_name}_wall_px",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[CAPTURE_TRAY_INNER_HALF_X + wt_half, 0.0, wall_cz],
            size=[wt_half, outer_hy, wall_hz],
            rgba=list(_TRAY_RIM_RGBA),
            **tray_common,
        )
        tray.add_geom(
            name=f"{tray_name}_wall_nx",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-(CAPTURE_TRAY_INNER_HALF_X + wt_half), 0.0, wall_cz],
            size=[wt_half, outer_hy, wall_hz],
            rgba=list(_TRAY_RIM_RGBA),
            **tray_common,
        )
        tray.add_geom(
            name=f"{tray_name}_wall_py",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, CAPTURE_TRAY_INNER_HALF_Y + wt_half, wall_cz],
            size=[CAPTURE_TRAY_INNER_HALF_X, wt_half, wall_hz],
            rgba=list(_TRAY_RIM_RGBA),
            **tray_common,
        )
        tray.add_geom(
            name=f"{tray_name}_wall_ny",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, -(CAPTURE_TRAY_INNER_HALF_Y + wt_half), wall_cz],
            size=[CAPTURE_TRAY_INNER_HALF_X, wt_half, wall_hz],
            rgba=list(_TRAY_RIM_RGBA),
            **tray_common,
        )


def _so101_xml_path() -> Path:
    import so101_nexus

    return Path(so101_nexus.__file__).resolve().parent / "assets" / "SO101_menagerie" / "so101.xml"


def build_chess_scene_spec(
    *,
    arm_xml_path: str | Path | None = None,
) -> tuple[mujoco.MjSpec, dict[str, ChessPieceSpec]]:
    """Build the full dual-arm SO-101 chess ``MjSpec`` and piece specifications."""
    physics = PhysicsConfig()
    spec = mujoco.MjSpec()
    spec.modelname = "so101_dual_chess"

    # Match vendored so101.xml option settings cleanly so MjSpec.attach has zero conflicts
    spec.option.timestep = physics.timestep_s
    spec.option.tolerance = physics.tolerance
    spec.option.iterations = physics.iterations
    spec.option.ls_iterations = physics.ls_iterations
    spec.option.impratio = physics.impratio
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    spec.visual.headlight.diffuse = [0.0, 0.0, 0.0]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.offsamples = 4
    spec.visual.global_.offwidth = 1024
    spec.visual.global_.offheight = 1024

    wb = spec.worldbody

    # Key spotlight + fill light (matching so101_nexus.scene conventions)
    wb.add_light(
        name="key_spotlight",
        pos=[1.0, 1.0, 3.5],
        dir=[-0.227, -0.268, -0.936],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        cutoff=25.0,
        exponent=1.0,
        diffuse=[0.55, 0.55, 0.55],
    )
    wb.add_light(
        name="fill_light",
        pos=[0.0, 0.0, 3.5],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.45, 0.45, 0.45],
        castshadow=False,
    )

    # Tabletop / ground plane
    wb.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, 0.0],
        size=[0.0, 0.0, 0.01],
        rgba=list(_GROUND_RGBA),
        contype=1,
        conaffinity=1,
        condim=4,
        friction=[0.8, 0.05, 0.001],
    )

    # Overhead camera: looking straight down at (0, 0, BOARD_TOP_Z).
    # Image UP = +X (White -> Black, rank 1 -> 8), image RIGHT = -Y (file h).
    # Achieved by rotating -90 deg around Z: quat = [cos(-pi/4), 0, 0, sin(-pi/4)].
    wb.add_camera(
        name="overhead",
        pos=[0.0, 0.0, 0.50],
        quat=[0.7071068, 0.0, 0.0, -0.7071068],
        fovy=44.0,
    )

    # Soft studio skybox
    spec.add_texture(
        name="studio_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.84, 0.88, 0.93],
        rgb2=[0.96, 0.97, 0.99],
        width=64,
        height=64,
    )

    # Spectator angled side camera (frames both arms, board, and trays)
    wb.add_camera(
        name="side",
        pos=[0.0, -0.68, 0.42],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.50, 0.866],
        fovy=46.0,
    )

    # Chessboard + capture trays
    border_textures = _ensure_border_textures()
    _add_chessboard_and_trays(spec, border_textures)

    # 32 chess pieces
    piece_specs = default_piece_specs()
    for pspec in piece_specs:
        _add_piece_body(wb, pspec)

    # Attach two SO-101 arms with distinct prefixes
    xml_path = Path(arm_xml_path) if arm_xml_path is not None else _so101_xml_path()
    white_arm_spec = mujoco.MjSpec.from_file(str(xml_path))
    black_arm_spec = mujoco.MjSpec.from_file(str(xml_path))

    # Add subtle team badge plaques on arm mounting plates (visual only)
    for arm_spec, badge_rgba in (
        (white_arm_spec, _WHITE_PIECE_RGBA),
        (black_arm_spec, _BLACK_PIECE_RGBA),
    ):
        base_body = arm_spec.worldbody.first_body()
        if base_body is not None:
            base_body.add_geom(
                name="team_badge",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.045, 0.0, 0.003],
                size=[0.008, 0.022, 0.003],
                rgba=list(badge_rgba),
                contype=0,
                conaffinity=0,
            )

    white_frame = wb.add_frame(pos=list(WHITE_ARM_POS), quat=list(WHITE_ARM_QUAT))
    black_frame = wb.add_frame(pos=list(BLACK_ARM_POS), quat=list(BLACK_ARM_QUAT))
    spec.attach(white_arm_spec, prefix="white_", frame=white_frame)
    spec.attach(black_arm_spec, prefix="black_", frame=black_frame)

    return spec, {p.name: p for p in piece_specs}


def compile_chess_scene(
    *,
    arm_xml_path: str | Path | None = None,
) -> tuple[mujoco.MjModel, dict[str, ChessPieceSpec]]:
    """Compile and return ``(MjModel, piece_specs)`` for the dual-arm chess scene."""
    spec, piece_specs = build_chess_scene_spec(arm_xml_path=arm_xml_path)
    model = spec.compile()
    return model, piece_specs


# ---------------------------------------------------------------------------
# Board-State Tracker (MuJoCo qpos <-> python-chess)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PiecePoseState:
    name: str
    color: str
    piece_type: str
    pos: np.ndarray
    quat: np.ndarray
    lin_vel: np.ndarray
    square: str | None
    upright: bool
    in_capture_tray: bool
    fallen: bool


class BoardStateTracker:
    """Tracks physical piece poses from ``data.qpos`` and syncs with ``python-chess``."""

    def __init__(
        self,
        model: mujoco.MjModel,
        piece_specs: dict[str, ChessPieceSpec],
    ) -> None:
        self.model = model
        self.piece_specs = piece_specs
        self._body_ids: dict[str, int] = {}
        self._qpos_addrs: dict[str, int] = {}
        self._dof_addrs: dict[str, int] = {}

        for name, pspec in piece_specs.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, pspec.joint_name)
            if bid < 0 or jid < 0:
                raise RuntimeError(f"Missing body/joint for chess piece {name!r}")
            self._body_ids[name] = bid
            self._qpos_addrs[name] = int(model.jnt_qposadr[jid])
            self._dof_addrs[name] = int(model.jnt_dofadr[jid])

        self.board = chess.Board()
        self.captured_white: list[str] = []
        self.captured_black: list[str] = []
        # Map piece_name -> promoted piece symbol (e.g. "Q") if promoted
        self.promoted_types: dict[str, str] = {}

    def reset(self, fen: str | None = None) -> None:
        self.board = chess.Board(fen) if fen is not None else chess.Board()
        self.captured_white.clear()
        self.captured_black.clear()
        self.promoted_types.clear()

    def piece_pose(self, data: mujoco.MjData, piece_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qa = self._qpos_addrs[piece_name]
        da = self._dof_addrs[piece_name]
        pos = data.qpos[qa : qa + 3].copy()
        quat = data.qpos[qa + 3 : qa + 7].copy()
        vel = data.qvel[da : da + 3].copy()
        return pos, quat, vel

    def is_in_capture_tray(self, pos: Sequence[float]) -> bool:
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        if z < -0.005 or z > 0.06:
            return False
        in_x = abs(x) <= CAPTURE_TRAY_INNER_HALF_X + 0.01
        in_y = abs(abs(y) - CAPTURE_TRAY_CENTER_Y) <= CAPTURE_TRAY_INNER_HALF_Y + 0.01
        return bool(in_x and in_y)

    def read_piece_states(self, data: mujoco.MjData) -> dict[str, PiecePoseState]:
        states: dict[str, PiecePoseState] = {}
        rot = np.zeros(9, dtype=np.float64)
        for name, pspec in self.piece_specs.items():
            pos, quat, vel = self.piece_pose(data, name)
            mujoco.mju_quat2Mat(rot, quat)
            up_z = float(rot[8])  # R[2, 2]
            upright = up_z >= 0.75
            sq = world_to_square(pos)
            in_tray = self.is_in_capture_tray(pos)
            fallen = (not upright) or (float(pos[2]) < -0.01)
            effective_type = self.promoted_types.get(name, pspec.piece_type)
            states[name] = PiecePoseState(
                name=name,
                color=pspec.color,
                piece_type=effective_type,
                pos=pos,
                quat=quat,
                lin_vel=vel,
                square=sq,
                upright=upright,
                in_capture_tray=in_tray,
                fallen=fallen,
            )
        return states

    def board_occupancy(self, data: mujoco.MjData) -> dict[str, PiecePoseState]:
        """Return mapping ``square -> PiecePoseState`` for upright pieces on the board."""
        states = self.read_piece_states(data)
        occ: dict[str, PiecePoseState] = {}
        for st in states.values():
            if st.square is not None and not st.in_capture_tray and st.upright:
                if st.square not in occ:
                    occ[st.square] = st
                else:
                    # Keep the piece closer to the square center
                    c = square_to_world(st.square)
                    d_new = np.hypot(st.pos[0] - c[0], st.pos[1] - c[1])
                    d_old = np.hypot(occ[st.square].pos[0] - c[0], occ[st.square].pos[1] - c[1])
                    if d_new < d_old:
                        occ[st.square] = st
        return occ

    def piece_on_square(self, data: mujoco.MjData, square: str) -> PiecePoseState | None:
        return self.board_occupancy(data).get(square)

    def fallen_pieces(self, data: mujoco.MjData) -> list[PiecePoseState]:
        return [st for st in self.read_piece_states(data).values() if st.fallen]

    def next_capture_slot(self, captured_color: str) -> tuple[int, np.ndarray]:
        lst = self.captured_white if captured_color == "white" else self.captured_black
        idx = min(len(lst), 15)
        return idx, capture_slot_world(captured_color, idx)

    def register_capture(self, piece_name: str) -> None:
        color = self.piece_specs[piece_name].color
        lst = self.captured_white if color == "white" else self.captured_black
        if piece_name not in lst:
            lst.append(piece_name)

    def is_legal_move(self, move_uci: str) -> bool:
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            return False
        return move in self.board.legal_moves

    def move_substeps(self, data: mujoco.MjData, move_uci: str) -> list[dict[str, Any]]:
        """Decompose a legal UCI move into physical pick-and-place sub-actions.

        Returns a list of sub-action dicts with keys:
        ``kind`` (``"capture"`` | ``"move"`` | ``"castle_rook"``),
        ``piece_name``, ``from_pos``, ``to_pos``, ``from_square``, ``to_square``.
        """
        move = chess.Move.from_uci(move_uci)
        if move not in self.board.legal_moves:
            raise ValueError(f"Illegal move {move_uci!r} for FEN {self.board.fen()}")

        from_sq = chess.square_name(move.from_square)
        to_sq = chess.square_name(move.to_square)
        occ = self.board_occupancy(data)

        mover = occ.get(from_sq)
        if mover is None:
            raise RuntimeError(f"No physical piece found on source square {from_sq!r}")

        actions: list[dict[str, Any]] = []

        # 1. Handle capture (regular or en passant)
        if self.board.is_capture(move):
            if self.board.is_en_passant(move):
                cap_file = chess.square_file(move.to_square)
                cap_rank = chess.square_rank(move.from_square)
                cap_sq = chess.square_name(chess.square(cap_file, cap_rank))
            else:
                cap_sq = to_sq
            captured = occ.get(cap_sq)
            if captured is not None:
                _, tray_pos = self.next_capture_slot(captured.color)
                actions.append(
                    {
                        "kind": "capture",
                        "piece_name": captured.name,
                        "from_square": cap_sq,
                        "to_square": "tray",
                        "from_pos": captured.pos.copy(),
                        "to_pos": tray_pos,
                    }
                )

        # 2. Primary piece move
        actions.append(
            {
                "kind": "move",
                "piece_name": mover.name,
                "from_square": from_sq,
                "to_square": to_sq,
                "from_pos": mover.pos.copy(),
                "to_pos": square_to_world(to_sq),
            }
        )

        # 3. Castling rook move
        if self.board.is_castling(move):
            rank_char = "1" if self.board.turn == chess.WHITE else "8"
            if chess.square_file(move.to_square) == 6:  # kingside (g-file)
                r_from, r_to = f"h{rank_char}", f"f{rank_char}"
            else:  # queenside (c-file)
                r_from, r_to = f"a{rank_char}", f"d{rank_char}"
            rook = occ.get(r_from)
            if rook is not None:
                actions.append(
                    {
                        "kind": "castle_rook",
                        "piece_name": rook.name,
                        "from_square": r_from,
                        "to_square": r_to,
                        "from_pos": rook.pos.copy(),
                        "to_pos": square_to_world(r_to),
                    }
                )

        return actions

    def apply_move(self, move_uci: str, moved_piece_name: str | None = None) -> chess.Move:
        """Advance the ``python-chess`` board state and record promotions/captures."""
        move = chess.Move.from_uci(move_uci)
        if move not in self.board.legal_moves:
            raise ValueError(f"Illegal move {move_uci!r}")
        if move.promotion is not None and moved_piece_name is not None:
            self.promoted_types[moved_piece_name] = chess.piece_symbol(move.promotion).upper()
        self.board.push(move)
        return move

    def physical_fen_pieces(self, data: mujoco.MjData) -> str:
        """Return piece-placement part of FEN reconstructed purely from ``data.qpos``."""
        occ = self.board_occupancy(data)
        rows: list[str] = []
        for rank in reversed(RANKS):
            empty = 0
            row_str = ""
            for file_ch in FILES:
                sq = f"{file_ch}{rank}"
                st = occ.get(sq)
                if st is None:
                    empty += 1
                else:
                    if empty > 0:
                        row_str += str(empty)
                        empty = 0
                    sym = st.piece_type if st.color == "white" else st.piece_type.lower()
                    row_str += sym
            if empty > 0:
                row_str += str(empty)
            rows.append(row_str)
        return "/".join(rows)

    def check_physical_sync(self, data: mujoco.MjData) -> tuple[bool, list[str]]:
        """Compare physical board occupancy from ``qpos`` against ``self.board``."""
        occ = self.board_occupancy(data)
        mismatches: list[str] = []
        for sq_idx in chess.SQUARES:
            sq_name = chess.square_name(sq_idx)
            expected = self.board.piece_at(sq_idx)
            actual = occ.get(sq_name)
            if expected is None and actual is None:
                continue
            if expected is None and actual is not None:
                mismatches.append(f"{sq_name}: expected empty, saw {actual.name}")
            elif expected is not None and actual is None:
                mismatches.append(f"{sq_name}: expected {expected.symbol()}, saw empty")
            else:
                assert expected is not None and actual is not None
                exp_sym = expected.symbol()
                act_sym = actual.piece_type if actual.color == "white" else actual.piece_type.lower()
                if exp_sym != act_sym:
                    mismatches.append(f"{sq_name}: expected {exp_sym}, saw {act_sym} ({actual.name})")
        return (len(mismatches) == 0), mismatches
