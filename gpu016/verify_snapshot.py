from pathlib import Path
import csv
import hashlib

root = Path(__file__).resolve().parent
with (root / "MANIFEST.csv").open(encoding="utf8", newline="") as stream:
    rows = list(csv.DictReader(stream))
failed = []
for row in rows:
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        failed.append(row["path"])
print(f"{len(rows)} entries, {len(failed)} mismatches")
if failed:
    raise SystemExit("\n".join(failed))
