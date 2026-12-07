"""Trajectory-tube construction and geometric prompts for SatMind."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_key(path: Path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def list_frame_files(video_path: str) -> List[Path]:
    root = Path(video_path)
    files = [path for path in root.iterdir() if path.suffix.lower() in IMG_EXTS]
    files.sort(key=natural_key)
    if not files:
        raise ValueError(f"Frame directory contains no images: {video_path}")
    return files


def read_frame_file(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Failed to read frame: {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@dataclass
class TrackTube:
    image: np.ndarray
    mask: np.ndarray
    frame_ids: List[int]
    bboxes: List[BBox]
    confidences: List[float]
    tracker: str
    layout: str

    def metadata(self):
        return {
            "tracker": self.tracker,
            "layout": self.layout,
            "frame_ids": self.frame_ids,
            "bboxes_xywh": [list(box) for box in self.bboxes],
            "confidences": [round(float(score), 4) for score in self.confidences],
            "tube_height": int(self.image.shape[0]),
            "tube_width": int(self.image.shape[1]),
        }


def mask_to_bbox(mask: np.ndarray) -> BBox:
    rows, cols = np.where(np.asarray(mask) > 0)
    if len(rows) == 0:
        raise ValueError("Cannot initialize tracker from an empty mask")
    x0, x1 = int(cols.min()), int(cols.max()) + 1
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def bbox_to_mask(shape: Sequence[int], bbox: BBox) -> np.ndarray:
    height, width = int(shape[0]), int(shape[1])
    x, y, w, h = clip_bbox(bbox, width, height)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y : y + h, x : x + w] = 1
    return mask


def clip_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x, y, w, h = [int(round(value)) for value in bbox]
    x = min(max(x, 0), max(width - 1, 0))
    y = min(max(y, 0), max(height - 1, 0))
    w = min(max(w, 1), width - x)
    h = min(max(h, 1), height - y)
    return x, y, w, h


def uniform_track_frame_ids(num_video_frames: int, first_frame_id: int, count: int) -> List[int]:
    if num_video_frames <= 0:
        raise ValueError("Video contains no frames")
    first_frame_id = min(max(int(first_frame_id), 0), num_video_frames - 1)
    count = min(max(int(count), 1), num_video_frames - first_frame_id)
    return sorted(set(np.linspace(first_frame_id, num_video_frames - 1, count, dtype=int).tolist()))


def _crop_with_context(frame: np.ndarray, mask: np.ndarray, context: float):
    x, y, w, h = mask_to_bbox(mask)
    side_w = max(2, int(round(w * (1.0 + 2.0 * context))))
    side_h = max(2, int(round(h * (1.0 + 2.0 * context))))
    cx, cy = x + w / 2, y + h / 2
    crop_box = clip_bbox(
        (int(round(cx - side_w / 2)), int(round(cy - side_h / 2)), side_w, side_h),
        frame.shape[1],
        frame.shape[0],
    )
    x0, y0, cw, ch = crop_box
    return frame[y0 : y0 + ch, x0 : x0 + cw], mask[y0 : y0 + ch, x0 : x0 + cw]


def _shared_motion_crop_box(masks: Sequence[np.ndarray], context: float) -> BBox:
    boxes = [mask_to_bbox(mask) for mask in masks]
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[0] + box[2] for box in boxes)
    y1 = max(box[1] + box[3] for box in boxes)
    union_w, union_h = x1 - x0, y1 - y0
    max_object_w = max(box[2] for box in boxes)
    max_object_h = max(box[3] for box in boxes)
    margin_x = max(max_object_w, int(round(union_w * context)))
    margin_y = max(max_object_h, int(round(union_h * context)))
    return clip_bbox(
        (x0 - margin_x, y0 - margin_y, union_w + 2 * margin_x, union_h + 2 * margin_y),
        masks[0].shape[1],
        masks[0].shape[0],
    )


def build_track_tube(
    frames: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    tile_size: int = 224,
    context: float = 0.25,
    layout: str = "motion",
    canvas_size: Optional[int] = None,
    grid_columns: Optional[int] = None,
):
    if not frames or len(frames) != len(masks):
        raise ValueError("Track tube requires the same non-zero number of frames and masks")
    columns = (
        int(grid_columns)
        if grid_columns is not None
        else int(np.ceil(np.sqrt(len(frames))))
    )
    if columns < 1 or columns * columns < len(frames):
        raise ValueError(
            f"grid_columns={columns} cannot hold {len(frames)} observations"
        )
    rows = int(np.ceil(len(frames) / columns))
    if canvas_size is None:
        canvas_height = rows * tile_size
        canvas_width = columns * tile_size
    else:
        if canvas_size < columns:
            raise ValueError(
                f"canvas_size={canvas_size} is too small for {columns} columns"
            )
        tile_size = canvas_size // columns
        canvas_height = canvas_size
        canvas_width = canvas_size
    tube_image = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    tube_mask = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    if layout not in {"motion", "centered"}:
        raise ValueError(f"Unsupported track-tube layout: {layout}")
    shared_box = _shared_motion_crop_box(masks, context) if layout == "motion" else None

    for index, (frame, mask) in enumerate(zip(frames, masks)):
        if shared_box is None:
            crop, crop_mask = _crop_with_context(frame, mask, context)
        else:
            x0, y0, width, height = shared_box
            crop = frame[y0 : y0 + height, x0 : x0 + width]
            crop_mask = mask[y0 : y0 + height, x0 : x0 + width]
        tile = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
        tile_mask = cv2.resize(
            crop_mask.astype(np.uint8),
            (tile_size, tile_size),
            interpolation=cv2.INTER_NEAREST,
        )
        row, column = divmod(index, columns)
        y0, x0 = row * tile_size, column * tile_size
        tube_image[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile
        tube_mask[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile_mask
    return tube_image, tube_mask


def format_trajectory_prompt(
    bboxes: Sequence[Sequence[float]],
    frame_ids: Sequence[int],
    width: int,
    height: int,
) -> str:
    """Format tracker geometry as a compact temporal cue for the language model."""
    observations = []
    for frame_id, bbox in zip(frame_ids, bboxes):
        x, y, box_w, box_h = [float(value) for value in bbox]
        observations.append(
            (
                int(frame_id),
                (x + box_w / 2) / width,
                (y + box_h / 2) / height,
                box_w / width,
                box_h / height,
            )
        )
    first, last = observations[0], observations[-1]
    dx, dy = last[1] - first[1], last[2] - first[2]
    encoded = "; ".join(
        f"f{frame_id}:({cx:.3f},{cy:.3f},{box_w:.3f},{box_h:.3f})"
        for frame_id, cx, cy, box_w, box_h in observations
    )
    return (
        "\nTracker trajectory cue: coordinates are normalized "
        "(center_x, center_y, width, height), ordered in time, with origin at "
        f"the upper-left (+x right, +y down): {encoded}. "
        f"First-to-last center displacement is ({dx:+.3f}, {dy:+.3f})."
    )
