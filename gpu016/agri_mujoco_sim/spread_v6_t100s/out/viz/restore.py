"""Restore the original browser data files with V6's own wire format."""
import hashlib
import json
from pathlib import Path
import os
import re
import zlib
import wire


def restore():
    os.chdir(Path(__file__).resolve().parent)
    catalog = json.loads(Path("catalog.js").read_text(encoding="utf8")[15:-1])
    assert len(catalog) == len({row["id"] for row in catalog}) == 605
    Path("data").mkdir(exist_ok=True)
    for item in catalog:
        key = item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Invalid record ID")
        packed = (Path("packed") / (key+".z")).read_bytes()
        name, digest, _ = zlib.decompress(packed).split(b"\0", 2)
        expected = "data/"+key+".js"
        if name.decode() != expected:
            raise ValueError("Archive path mismatch")
        path = Path(expected)
        if not path.exists():
            wire.unpack(packed)
        if hashlib.sha256(path.read_bytes()).hexdigest().encode()!=digest:
            raise ValueError("Source hash mismatch in "+expected)
    print("Verified 605 datasets. Open play.html.")


if __name__=="__main__":
    restore()
