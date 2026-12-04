#!/usr/bin/env python3
"""Launch full 370k-pool Microduck empathy distillation on Hugging Face Jobs.

Mirrors `src/duckbatch/hf_job.py`: clones the pushed commit, downloads
`HuggingFaceM4/reachy-gestures` (teacher) and `HuggingFaceM4/reachy-gestures-data`
(`splits/agreed/*` + `pools/*.jsonl`), distills all 6 layers of
`sentence-transformers/all-MiniLM-L6-v2` (21.8 MB int8) for 15 epochs at T=4.0,
runs `eval_empathy.py --mode native`, and uploads the record + ONNX student to
a Hugging Face dataset repo.

    python scripts/hf_job_empathy.py --dataset <you>/duckbatch-records --dry-run
    python scripts/hf_job_empathy.py --dataset <you>/duckbatch-records --flavor a100-large
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO = "https://github.com/craigm26/duckbatch.git"
IMAGE = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
DEFAULT_FLAVOR = "l4x1"

BOOTSTRAP = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -qq -y --no-install-recommends git curl ca-certificates >/dev/null
pip install -q --upgrade pip
pip install -q "transformers<5" "tokenizers" "onnx>=1.20" "onnxruntime>=1.24" "huggingface_hub>=0.27" "numpy>=1.26"

git clone -q "$REPO" /work && cd /work && git checkout -q "$COMMIT"

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "HuggingFaceM4/reachy-gestures",
    allow_patterns=["model.safetensors", "config.json", "gesture_heads.npz", "gesture_labels.json", "tokenizer*", "special_tokens_map.json"],
    local_dir="/work/cache/reachy-gestures",
)
snapshot_download(
    "HuggingFaceM4/reachy-gestures-data",
    repo_type="dataset",
    allow_patterns=["splits/agreed/*", "pools/*.jsonl"],
    local_dir="/work/cache/reachy-gestures-data",
)
print("[job] teacher and 370k pools downloaded", flush=True)
PY

PYTHONPATH=src python -u scripts/train_empathy_student.py \
    --base "$BASE_MODEL" \
    --data-dir /work/cache/reachy-gestures-data/splits/agreed \
    --pools-dir /work/cache/reachy-gestures-data/pools \
    --teacher-dir /work/cache/reachy-gestures \
    --out "/work/out/$RUN_NAME" \
    --languages "$LANGUAGES" \
    --epochs "$EPOCHS" \
    --batch 128 \
    --lr 4e-5 \
    --head-lr 2e-3 \
    --distill-weight 1.0 \
    --distill-temp 4.0 \
    --freeze-bottom 0 \
    --native-repeat 25

PYTHONPATH=src python -u scripts/eval_empathy.py \
    --mode native \
    --model-dir "/work/out/$RUN_NAME/model" \
    --data-dir /work/cache/reachy-gestures-data/splits/agreed \
    --threads 1 \
    --out "/work/out/$RUN_NAME"

python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(os.environ["DATASET"], repo_type="dataset", exist_ok=True)
run_name = os.environ["RUN_NAME"]
api.upload_folder(
    repo_id=os.environ["DATASET"],
    repo_type="dataset",
    folder_path=f"/work/out/{run_name}",
    path_in_repo=f"empathy/{os.environ.get('JOB_ID', 'job')}/{run_name}",
    commit_message=f"duckbatch empathy HF Job {run_name} @ {os.environ['COMMIT'][:7]}",
)
print("[job] student + eval report uploaded", flush=True)
PY
"""


def _head_commit(allow_unpushed: bool) -> str:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if not allow_unpushed:
        pushed = subprocess.run(["git", "branch", "-r", "--contains", sha], capture_output=True, text=True).stdout.strip()
        if not pushed:
            raise SystemExit(
                f"commit {sha[:7]} is not on any remote branch: push it first so the HF Job can clone it."
            )
    return sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="HF dataset repo to upload student + report to")
    ap.add_argument("--run-name", default="e004-minilm-l6-370k")
    ap.add_argument("--base", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--languages", choices=["en", "all"], default="en")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--flavor", default=DEFAULT_FLAVOR)
    ap.add_argument("--timeout", default="3h")
    ap.add_argument("--commit", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    commit = args.commit or _head_commit(allow_unpushed=args.dry_run)
    env = {
        "REPO": REPO,
        "COMMIT": commit,
        "DATASET": args.dataset,
        "RUN_NAME": args.run_name,
        "BASE_MODEL": args.base,
        "LANGUAGES": args.languages,
        "EPOCHS": str(args.epochs),
    }
    print(
        f"[hf-job-empathy] {args.run_name} ({args.base}, lang={args.languages}, {args.epochs} ep, 370k pools) "
        f"@ {commit[:7]} on {args.flavor} -> datasets/{args.dataset}"
    )
    print(f"[hf-job-empathy] image {IMAGE}; timeout {args.timeout}")
    if args.dry_run:
        print("[hf-job-empathy] dry run: nothing submitted")
        return

    from huggingface_hub import HfApi, get_token

    token = os.environ.get("HF_TOKEN") or get_token() or ""
    if not token:
        raise SystemExit("HF_TOKEN is not set and no cached `hf auth` token was found.")

    api = HfApi(token=token)
    job = api.run_job(
        image=IMAGE,
        command=["bash", "-lc", BOOTSTRAP],
        flavor=args.flavor,
        timeout=args.timeout,
        env=env,
        secrets={"HF_TOKEN": token},
    )
    print(f"[hf-job-empathy] submitted job {job.id} ({job.url})")


if __name__ == "__main__":
    main()
