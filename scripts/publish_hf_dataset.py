"""Publish one world's exported dataset into the umbrella VoiceReasoningGym dataset repo on the Hugging Face Hub.

Each world becomes two configs, `<world>-tasks` and `<world>-episodes`, stored as Parquet under `<world>/` so that
worlds stay independent and every config loads with `load_dataset(repo, config)`.

    # inside the world's own environment
    vrgym export-dataset --runs runs/release --out /tmp/ds_eoc
    HF_TOKEN=... python scripts/publish_hf_dataset.py --world electrician-on-call --export /tmp/ds_eoc \
        --repo VoiceReasoningGym/VoiceReasoningGym [--card README_dataset.md] [--private]

Requires `datasets` and `huggingface_hub`. The token is read from HF_TOKEN (or your `huggingface-cli login`).
"""
import argparse
import json
from pathlib import Path

from datasets import Audio, Dataset, load_dataset
from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", required=True, help="world directory name, e.g. electrician-on-call")
    ap.add_argument("--export", required=True, type=Path, help="output of `vrgym export-dataset` (episodes/, tasks/)")
    ap.add_argument("--repo", default="VoiceReasoningGym/VoiceReasoningGym")
    ap.add_argument("--card", type=Path, help="umbrella dataset card (root README.md) to upload first")
    ap.add_argument("--private", action="store_true", help="create the repo as private")
    a = ap.parse_args()

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    if a.card:
        api.upload_file(path_or_fileobj=str(a.card), path_in_repo="README.md", repo_id=a.repo, repo_type="dataset",
                        commit_message="Update dataset card")

    tasks = load_dataset("json", data_files=str(a.export / "tasks" / "tasks.jsonl"), split="train")
    tasks.push_to_hub(a.repo, config_name=f"{a.world}-tasks", data_dir=f"{a.world}/tasks/data", split="train",
                      private=a.private, commit_message=f"{a.world}: benchmark task cards")
    data = a.export / "episodes" / "data"   # metadata rows hold whole transcripts: too big for the audiofolder parser
    rows = [json.loads(line) for line in open(data / "metadata.jsonl")]
    for r in rows:
        r["audio"] = str(data / r.pop("file_name"))
    episodes = Dataset.from_list(rows).cast_column("audio", Audio())
    episodes.push_to_hub(a.repo, config_name=f"{a.world}-episodes", data_dir=f"{a.world}/episodes/data",
                         split="train", private=a.private, commit_message=f"{a.world}: recorded calls")

    for part in ("tasks", "episodes"):   # per-world field reference, kept next to the data
        card = a.export / part / "README.md"
        if card.exists():
            text = card.read_text()
            if text.startswith("---"):   # only the root card's YAML is used by the Hub
                text = text.split("---", 2)[2].lstrip()
            api.upload_file(path_or_fileobj=text.encode(), path_in_repo=f"{a.world}/{part}/README.md", repo_id=a.repo,
                            repo_type="dataset", commit_message=f"{a.world}: {part} field reference")
    print(f"published {a.world}: {len(tasks)} tasks, {len(episodes)} episodes -> https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()
