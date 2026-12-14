#!/usr/bin/env bash
# Publish the engine to a Hugging Face Space.
#
# The Space gets a build context, not the whole repository: the Dockerfile, the
# Python package and the Space's own README. No front end, no tests, no cache,
# and no .env -- the API key is a Space secret, set once, never committed.
#
#   HF_TOKEN=... deploy/push_space.sh <owner>/<space-name>
set -euo pipefail

SPACE="${1:?usage: push_space.sh <owner>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp "$ROOT/Dockerfile" "$ROOT/pyproject.toml" "$STAGE/"
cp "$ROOT/deploy/SPACE_README.md" "$STAGE/README.md"
mkdir -p "$STAGE/src"
cp -R "$ROOT/src/cascade" "$STAGE/src/cascade"
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} +

python - "$SPACE" "$STAGE" <<'PY'
import sys
from huggingface_hub import HfApi

space, stage = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(
    folder_path=stage,
    repo_id=space,
    repo_type="space",
    commit_message="Deploy Cascade engine",
)
print(f"pushed -> https://huggingface.co/spaces/{space}")
PY
