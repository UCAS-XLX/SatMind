#!/usr/bin/env python3
"""Materialize trajectory-tube representations for SatMind training."""

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from satmind.mm_utils import annToMask
from satmind.tracking import format_trajectory_prompt


def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def encode_mask(mask):
    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def first_video_region(record, selected_regions=None):
    source_id = record.get("metadata", {}).get("source_id")
    selected = selected_regions.get(source_id) if selected_regions else None
    if selected and selected.get("multi_frame_annotation"):
        annotations = selected["multi_frame_annotation"]
        frame_id = min(annotations, key=lambda value: int(value))
        annotation = annotations[frame_id]
        if isinstance(annotation, dict) and "segmentation" in annotation:
            annotation = annotation["segmentation"]
        return (
            int(frame_id),
            annToMask(annotation, selected["height"], selected["width"]),
            "selected_regions_multi_frame_annotation",
        )

    frame_ids = []
    masks = []
    for annotation in record["masks"]:
        for frame_id, region in annotation.items():
            frame_ids.append(int(frame_id))
            masks.append(annToMask(region, record["height"], record["width"]))
    if not masks:
        raise ValueError("Record has no video region")
    order = np.argsort(frame_ids)
    first = int(order[0])
    return frame_ids[first], masks[first], "record_first_frame_region"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--data-folder", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--tube-dir", required=True)
    parser.add_argument("--selected-regions-jsonl")
    parser.add_argument("--tracker", choices=("memtrack",), default="memtrack")
    parser.add_argument("--track-frames", type=int, default=4)
    parser.add_argument("--tile-size", type=int, default=224)
    parser.add_argument("--track-context", type=float, default=0.25)
    parser.add_argument("--track-layout", choices=("motion", "centered"), default="motion")
    parser.add_argument("--memtrack-repo")
    parser.add_argument("--memtrack-checkpoint")
    parser.add_argument("--memtrack-config")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-id")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--inject-track-coordinates", action="store_true")
    args = parser.parse_args()

    data_folder = Path(args.data_folder)
    output_jsonl = Path(args.output_jsonl)
    tube_dir = Path(args.tube_dir)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tube_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(args.input_jsonl)
    selected_regions = {}
    if args.selected_regions_jsonl:
        selected_regions = {
            record["id"]: record for record in load_jsonl(args.selected_regions_jsonl)
        }
    if args.sample_id is not None:
        records = [record for record in records if record["id"] == args.sample_id]
        if not records:
            raise ValueError(f"Sample id not found: {args.sample_id}")
    records = [
        record
        for index, record in enumerate(records)
        if index % args.num_workers == args.worker_index
    ]
    if args.limit is not None:
        records = records[: args.limit]

    memtrack_backend = None
    missing = [
        name
        for name, value in (
            ("--memtrack-repo", args.memtrack_repo),
            ("--memtrack-checkpoint", args.memtrack_checkpoint),
            ("--memtrack-config", args.memtrack_config),
        )
        if not value
    ]
    if missing:
        parser.error(f"{', '.join(missing)} required with --tracker memtrack")

    converted = []
    for index, source in enumerate(records, start=1):
        record = copy.deepcopy(source)
        if not record.get("video"):
            converted.append(record)
            continue

        tube_path = tube_dir / f"{record['id']}.jpg"
        metadata_path = tube_dir / f"{record['id']}.json"
        if tube_path.exists() and metadata_path.exists() and not args.overwrite:
            tracked_region = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            first_frame_id, initial_mask, initialization_source = first_video_region(
                record,
                selected_regions=selected_regions,
            )
            video_path = data_folder / record["video"][0]
            if memtrack_backend is None:
                from satmind.memtrack_backend import MemTrackBackend
                memtrack_backend = MemTrackBackend(
                    repo_path=args.memtrack_repo,
                    checkpoint_path=args.memtrack_checkpoint,
                    config_path=args.memtrack_config,
                    gpu=args.gpu,
                )
            tube = memtrack_backend.build_track_tube(
                video_path=str(video_path),
                initial_mask=initial_mask,
                first_frame_id=first_frame_id,
                track_frames=args.track_frames,
                tile_size=args.tile_size,
                context=args.track_context,
                layout=args.track_layout,
            )
            cv2.imwrite(str(tube_path), cv2.cvtColor(tube.image, cv2.COLOR_RGB2BGR))
            tracked_region = {
                "image": str(tube_path.relative_to(data_folder))
                if tube_path.is_relative_to(data_folder)
                else str(tube_path),
                "mask": encode_mask(tube.mask),
                "height": int(tube.mask.shape[0]),
                "width": int(tube.mask.shape[1]),
                "initialization_source": initialization_source,
                **tube.metadata(),
            }
            metadata_path.write_text(
                json.dumps(tracked_region, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        if tracked_region.get("tracker") != "memtrack_seq_satellite":
            raise ValueError(f"Non-MemTrackSeq tube for {record['id']}; use --overwrite.")
        record["tracked_region"] = tracked_region
        record.setdefault("metadata", {})["region_input_mode"] = "tracker_guided_track_tube"
        if args.inject_track_coordinates and record["metadata"].get("trajectory_adapter") != "normalized_coordinate_prompt_v1":
            record["conversations"][0]["value"] += format_trajectory_prompt(
                tracked_region["bboxes_xywh"],
                tracked_region["frame_ids"],
                record["width"],
                record["height"],
            )
            record["metadata"]["trajectory_adapter"] = "normalized_coordinate_prompt_v1"
        converted.append(record)
        print(f"[{index}/{len(records)}] {record['id']}", flush=True)

    with output_jsonl.open("w", encoding="utf-8") as handle:
        for record in converted:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print({"output": str(output_jsonl), "records": len(converted)}, flush=True)


if __name__ == "__main__":
    main()
