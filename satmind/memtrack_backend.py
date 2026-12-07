"""MemTrackSeq adapter for building SatMind trajectory-tube representations."""

import sys
import types
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .tracking import (
    TrackTube,
    bbox_to_mask,
    build_track_tube,
    clip_bbox,
    list_frame_files,
    mask_to_bbox,
    read_frame_file,
    uniform_track_frame_ids,
)


class MemTrackBackend:
    """Reuse one satellite-specific MemTrackSeq model across video sequences."""

    def __init__(
        self,
        repo_path: str,
        checkpoint_path: str,
        config_path: str,
        gpu: int = 0,
    ):
        self.repo_path = Path(repo_path).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.config_path = Path(config_path).resolve()
        for path in (self.repo_path, self.checkpoint_path, self.config_path):
            if not path.exists():
                raise FileNotFoundError(path)
        if not torch.cuda.is_available():
            raise RuntimeError("MemTrackSeq requires a CUDA GPU")

        torch.cuda.set_device(gpu)
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))

        try:
            import visdom  # noqa: F401
        except ImportError:
            # Visdom is imported by BaseTracker even when debugging is disabled.
            visdom_stub = types.ModuleType("visdom")
            visdom_stub.Visdom = type("UnavailableVisdom", (), {})
            visdom_stub.server = types.ModuleType("visdom.server")
            sys.modules["visdom"] = visdom_stub
            sys.modules["visdom.server"] = visdom_stub.server

        from lib.config.memtrack_seq.config import cfg, update_config_from_file
        from lib.test.tracker.memtrack_seq import MemTrackSeq
        from lib.test.utils import TrackerParams

        update_config_from_file(str(self.config_path))
        # Load only the supplied tracking checkpoint.
        cfg.MODEL.PRETRAIN_PTH = ""

        params = TrackerParams()
        params.cfg = cfg
        params.template_factor = cfg.TEST.TEMPLATE_FACTOR
        params.template_size = cfg.TEST.TEMPLATE_SIZE
        params.search_factor = cfg.TEST.SEARCH_FACTOR
        params.search_size = cfg.TEST.SEARCH_SIZE
        params.checkpoint = str(self.checkpoint_path)
        params.debug = 0
        params.save_all_boxes = False

        self.tracker = MemTrackSeq(params, dataset_name="satmtb")

    def build_track_tube(
        self,
        video_path: str,
        initial_mask: np.ndarray,
        first_frame_id: int = 0,
        track_frames: int = 4,
        tile_size: int = 224,
        context: float = 0.25,
        layout: str = "motion",
        max_tracking_gap: Optional[int] = None,
        canvas_size: Optional[int] = None,
        grid_columns: Optional[int] = None,
    ) -> TrackTube:
        path = Path(video_path)
        frame_files = list_frame_files(video_path) if path.is_dir() else None
        if frame_files is None:
            from decord import VideoReader, cpu

            reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=2)
            num_frames = len(reader)
        else:
            reader = None
            num_frames = len(frame_files)
        frame_ids = uniform_track_frame_ids(num_frames, first_frame_id, track_frames)
        if max_tracking_gap is not None:
            last_frame_id = min(frame_ids[-1], first_frame_id + int(max_tracking_gap))
            frame_ids = uniform_track_frame_ids(
                last_frame_id + 1,
                first_frame_id,
                track_frames,
            )

        target_set = set(frame_ids)
        initial_bbox = mask_to_bbox(initial_mask)
        first_frame = (
            read_frame_file(frame_files[first_frame_id])
            if frame_files is not None
            else reader[first_frame_id].asnumpy()
        )
        self.tracker.initialize(
            first_frame,
            {"init_bbox": [float(value) for value in initial_bbox]},
        )

        frames, masks, bboxes, confidences = [], [], [], []
        for frame_id in range(first_frame_id, frame_ids[-1] + 1):
            if frame_id == first_frame_id:
                frame = first_frame
            elif frame_files is not None:
                frame = read_frame_file(frame_files[frame_id])
            else:
                frame = reader[frame_id].asnumpy()
            if frame_id == first_frame_id:
                bbox = initial_bbox
            else:
                output = self.tracker.track(frame)
                bbox = clip_bbox(output["target_bbox"], frame.shape[1], frame.shape[0])
            if frame_id in target_set:
                frames.append(frame)
                masks.append(bbox_to_mask(frame.shape[:2], bbox))
                bboxes.append(bbox)
                confidences.append(1.0)

        tube_image, tube_mask = build_track_tube(
            frames,
            masks,
            tile_size=tile_size,
            context=context,
            layout=layout,
            canvas_size=canvas_size,
            grid_columns=grid_columns,
        )
        return TrackTube(
            image=tube_image,
            mask=tube_mask,
            frame_ids=frame_ids,
            bboxes=bboxes,
            confidences=confidences,
            tracker="memtrack_seq_satellite",
            layout=layout,
        )
