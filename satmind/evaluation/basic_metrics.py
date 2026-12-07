"""Compute reference-based NLP metrics and closed-form QA accuracy."""

import argparse
import json
import re
import statistics
from pathlib import Path

from nltk.translate.meteor_score import single_meteor_score
from rouge_score import rouge_scorer


OPEN_TASKS = {"video_description", "future_motion_prediction"}
CLOSED_TASKS = {"start_end_qa", "direction_qa", "trajectory_attribute_qa"}


def load_records(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def option(text: str):
    match = re.search(r"\b([A-D])\b", str(text).upper())
    return match.group(1) if match else None


def mean(values):
    return round(statistics.fmean(values) * 100, 4) if values else None


def evaluate(records):
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    grouped = {}
    for record in records:
        task = record["task"]
        prediction = str(record["prediction"]).strip()
        reference = str(record["reference_answer"]).strip()
        bucket = grouped.setdefault(task, {"count": 0, "meteor": [], "rouge_l": [], "correct": []})
        bucket["count"] += 1
        if task in OPEN_TASKS:
            bucket["meteor"].append(
                single_meteor_score(reference.split(), prediction.split())
            )
            bucket["rouge_l"].append(rouge.score(reference, prediction)["rougeL"].fmeasure)
        elif task in CLOSED_TASKS:
            bucket["correct"].append(float(option(prediction) == option(reference)))
        else:
            raise ValueError(f"Unsupported task: {task}")

    return {
        task: {
            "count": values["count"],
            "meteor": mean(values["meteor"]),
            "rouge_l": mean(values["rouge_l"]),
            "accuracy": mean(values["correct"]),
        }
        for task, values in grouped.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(load_records(args.predictions)), indent=2))


if __name__ == "__main__":
    main()
