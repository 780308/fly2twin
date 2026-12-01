#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import time

artifacts = Path(os.environ["E00_ARTIFACT_DIR"])
time.sleep(8)
payload = bytes(range(256)) * 65536
(artifacts / "sample.bin").write_bytes(payload)
total = sum(x * x for x in range(10001))
assert total == 333383335000
record = {"cpu_sum_of_squares": total, "sample_bytes": len(payload),
          "sample_sha256": hashlib.sha256(payload).hexdigest()}
(artifacts / "cpu_probe.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record))
PY
