#!/usr/bin/env bash
# Run from a clean checkout with no runtime data or Python packages on the import path.
set -euo pipefail
trap 'echo "For the original sealed Phase XVII checkout run: bash maintenance/validate17.sh" >&2' ERR
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
set -x
git rev-parse HEAD
python3 -V
python3 -B -m scripts.phase16.recheck
python3 -B -m unittest -v scripts.phase16.test_portable
python3 -B -m scripts.phase17.recheck
python3 -B -m scripts.phase17.recheck --query new2_01_h018
python3 -B -m unittest -v scripts.phase17.test_portable
python3 -B -S -m scripts.phase17.recheck --batch icl --query confirm1_08_h018
python3 -B -S -m scripts.phase17.recheck --batch route17 --tag AlexNet_V11_SIFT --query new3_06_h018
for directory in old confirmation old_triggers; do
    python3 -B -S -m scripts.phase17.costs recheck "study/phase17/evidence/costs/$directory"
done
git diff --check
git diff --check 2a8aa851de645dc465581ddaf7f63a4a444352de HEAD
git status --short --branch
test -z "$(git status --porcelain --untracked-files=all)"
