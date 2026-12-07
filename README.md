# SatMind: A Benchmark and Baseline for Target-Centric Satellite Video Understanding

**AAAI 2027**

[Project page](https://satmind-aaai27.resplendentoriole32.chatgpt.site/) | [Dataset](https://huggingface.co/datasets/AndyXu11/satmindbench)

SatMind answers questions about a specified object in a satellite video. A region in the first annotated frame identifies the target. SatMind uses MemTrackSeq to follow it through the clip and passes a trajectory tube, a tiled view of the tracked target, to the video-language model.

[SatMind-Bench](https://huggingface.co/datasets/AndyXu11/satmindbench) covers target description, future motion prediction, start and end locations, motion direction, and trajectory attributes.

## Code organization

| Module | Implementation |
| --- | --- |
| GSCE | `satmind/model/encoder.py`, `satmind/model/videollama3_arch.py` |
| TRE | `satmind/model/region_encoder.py` |
| TRPTM | `satmind/memtrack_backend.py`, `satmind/tracking.py` |
| TMD | `satmind/model/videollama3_qwen2.py`, `satmind/model/videollama3_arch.py` |

## Install

Use Python 3.10 or later. For training and inference, install a CUDA build of [PyTorch and torchvision](https://pytorch.org/get-started/locally/) that matches your system. Install FFmpeg if you use video files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,metrics]'
cp configs/paths.env.example configs/paths.env
```

Set the paths you need in `configs/paths.env`. Training starts from Qwen2.5-7B and uses a SigLIP-NaViT vision encoder. To run inference, supply a trained SatMind checkpoint and the satellite MemTrackSeq checkpoint and configuration. Obtain MemTrack and install its dependencies separately:

```bash
git clone https://github.com/jiawei-zhou/MemTrack.git third_party/MemTrack
```

Set `MEMTRACK_REPO` to that checkout. This archive contains source code only; it does not include checkpoints or video data.

## Run inference

Create `sample.json` next to a local video. Set `frame_size` to `[width, height]` in pixels and `first_frame_bbox_xywh` to the target's box as `[x, y, width, height]`. The box origin is the upper-left corner. `first_frame_id` is zero-based.

```json
{
  "video": "clip.mp4",
  "frame_size": [768, 432],
  "first_frame_id": 0,
  "first_frame_bbox_xywh": [100, 120, 32, 24],
  "question": "In which direction does the highlighted <region> move?"
}
```

```bash
source configs/paths.env
satmind-infer \
  --model-path "$SATMIND_MODEL_PATH" \
  --sample sample.json \
  --memtrack-repo "$MEMTRACK_REPO" \
  --memtrack-checkpoint "$MEMTRACK_CHECKPOINT" \
  --memtrack-config "$MEMTRACK_CONFIG"
```

The command prints one answer. It uses two global frames, four tracked time steps and normalized trajectory coordinates by default. For future motion prediction, pass only the observed prefix (the first 30% of the clip), not the full video. The inference command does not crop the video automatically.

## Train

Run the stages in order. Use `STAGE1_CHECKPOINT` or `STAGE2_CHECKPOINT` to resume from a stage checkpoint in a different location. Set `NPROC_PER_NODE` to the number of GPUs to use.

| Stage | Data variable | Script |
| --- | --- | --- |
| Generic region-language alignment | `STAGE1_DATA` | `scripts/train_stage1_region_alignment.sh` |
| Satellite target identity pretraining | `STAGE2_DATA` | `scripts/train_stage2_stip.sh` |
| Trajectory instruction tuning | `STAGE3_DATA` | `scripts/train_stage3_multitask.sh` |

```bash
bash scripts/train_stage1_region_alignment.sh
bash scripts/train_stage2_stip.sh
bash scripts/train_stage3_multitask.sh
```

The scripts read data paths from `configs/paths.env`. Set `DATA_ROOT` to the directory that contains the paths used in your records. For Stage 3 with SatMind-Bench, set it to the extracted `satmindbench/` directory and set `STAGE3_DATA` to its `annotations/satmind/train.jsonl`. The other stages need their own training records.

The loader accepts JSON or JSONL. Each record contains `conversations`, dimensions, a media reference (`image` or `video`), and region annotations (`masks`). A video path may point to a frame directory. For video training with tracker input, `tracked_region` holds the tube image, its mask, frame indices, and boxes. The SatMind annotation variant already includes these fields. To generate them for your own records:

```bash
source configs/paths.env
python scripts/build_trajectory_tubes.py \
  --input-jsonl "$DATA_ROOT/train.jsonl" \
  --data-folder "$DATA_ROOT" \
  --output-jsonl "$DATA_ROOT/train_with_tubes.jsonl" \
  --tube-dir "$DATA_ROOT/trajectory_tubes" \
  --tracker memtrack --track-frames 4 \
  --memtrack-repo "$MEMTRACK_REPO" \
  --memtrack-checkpoint "$MEMTRACK_CHECKPOINT" \
  --memtrack-config "$MEMTRACK_CONFIG"
```

Stage 3 uses two global frames, ten region prototypes, 10% temporal token retention, and normalized tracker coordinates. For future motion prediction, the input clips and precomputed tubes must contain only the observed prefix (first 30%).

## Evaluate

For local scores, put `task`, `prediction`, and `reference_answer` in each record. Use `video_description` for the description task, `future_motion_prediction` for prediction, or `start_end_qa`, `direction_qa`, and `trajectory_attribute_qa` for multiple-choice questions. The scorer reports METEOR and ROUGE-L for text answers and option accuracy for multiple-choice answers.

```bash
python -m nltk.downloader wordnet
python -m satmind.evaluation.basic_metrics predictions.jsonl
```

TE uses GPT-4o to score target correspondence (TC), spatial-temporal description (STD), future motion consistency (FMC, prediction only), and hallucination degree (HD). The component scores range from 0 to 5 and are reported on a 0–100 scale. Overall TE is `(3 * TE_description + 4 * TE_future) / 7`.

Set `OPENAI_API_KEY` in your environment (do not commit the key). The default endpoint is the OpenAI API; `TE_JUDGE_BASE_URL` can override it. The judge sends candidate and reference text to the endpoint. Its input is a JSON array containing `sequence`, `sequence_summary`, and `model_output` (optional `status`). Sequence names containing `first_description` or `future` select the task.

```bash
python scripts/evaluate_te.py --result SatMind=predictions.json --output-dir outputs/te
```

Use a new output directory when changing the judge or migrating old evaluation results. The script writes `scores.jsonl`, `summary.json`, and `summary.csv`.

Run the lightweight evaluation and geometry tests with `python -m unittest discover -s tests`.

## Citation and licenses

Please cite *SatMind: A Benchmark and Baseline for Target-Centric Satellite Video Understanding* when using this code or SatMind-Bench.

Original SatMind code is licensed under the [Apache License, Version 2.0](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream code notices. Model weights and SatMind-Bench data have separate terms.
