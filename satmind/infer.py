# Modified by the SatMind project from VideoRefer-VideoLLaMA3.
# Reworked the example into a command-line entry point for tracked regions.

"""Run SatMind inference on one sample."""

import argparse
import json
from pathlib import Path

import torch

from satmind import disable_torch_init, get_model_output, model_init
from satmind.memtrack_backend import MemTrackBackend
from satmind.mm_utils import load_video
from satmind.tracking import bbox_to_mask, format_trajectory_prompt


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_sample(sample_path: str):
    path = Path(sample_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        sample = json.load(handle)
    return path.parent, sample


def run_inference(args):
    sample_root, sample = load_sample(args.sample)
    video_path = resolve_path(sample_root, sample["video"])
    width, height = sample["frame_size"]
    initial_mask = bbox_to_mask(
        (height, width),
        tuple(sample["first_frame_bbox_xywh"]),
    )

    tracker = MemTrackBackend(
        repo_path=args.memtrack_repo,
        checkpoint_path=args.memtrack_checkpoint,
        config_path=args.memtrack_config,
        gpu=args.gpu,
    )
    trajectory_tube = tracker.build_track_tube(
        video_path=str(video_path),
        initial_mask=initial_mask,
        first_frame_id=int(sample.get("first_frame_id", 0)),
        track_frames=args.target_time_steps,
        layout="motion",
        canvas_size=448,
        grid_columns=2,
    )

    disable_torch_init()
    model, _, tokenizer = model_init(
        args.model_path,
        model_type="satmind",
        device_map={"": f"cuda:{args.gpu}"},
    )
    video = load_video(str(video_path), max_frames=args.global_frames)
    masks = torch.from_numpy(trajectory_tube.mask[None]).to(torch.uint8)
    question = sample["question"]
    if args.inject_track_coordinates and "Tracker trajectory cue:" not in question:
        question += format_trajectory_prompt(
            trajectory_tube.bboxes, trajectory_tube.frame_ids, width, height
        )
    answer = get_model_output(
        video,
        question,
        model=model,
        tokenizer=tokenizer,
        masks=masks,
        mask_ids=[0],
        region_frames=[trajectory_tube.image],
        modal="video",
        max_new_tokens=args.max_new_tokens,
    )
    print(answer)


def build_parser():
    parser = argparse.ArgumentParser(description="Run SatMind on one sample.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--memtrack-repo", required=True)
    parser.add_argument("--memtrack-checkpoint", required=True)
    parser.add_argument("--memtrack-config", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--global-frames", type=int, default=2)
    parser.add_argument("--target-time-steps", type=int, default=4)
    parser.add_argument("--inject-track-coordinates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser


def main():
    run_inference(build_parser().parse_args())


if __name__ == "__main__":
    main()
