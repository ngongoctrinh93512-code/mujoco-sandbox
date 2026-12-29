import hashlib, io, sys, tarfile, urllib.request, zipfile
from pathlib import Path
import zstandard

if sys.prefix == sys.base_prefix or Path(sys.prefix).name != ".venv_dem":
    raise SystemExit("Use .venv_dem")
url = "https://conda.anaconda.org/conda-forge/win-64/msmpi-10.1.1-h10f94be_9.conda"
cache = Path(__file__).resolve().parents[1] / "local/msmpi.conda"
raw = cache.read_bytes() if cache.exists() else urllib.request.urlopen(url, timeout=90).read()
if hashlib.sha256(raw).hexdigest() != "8beb4a5e31b4f235d5792d72c3a5329915886b9c84cef4df5e2b9ed1ee3701f1":
    raise SystemExit("Unexpected MS-MPI package checksum")
target = Path(sys.prefix) / "Lib/site-packages/lammps/msmpi.dll"
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    pkg = next(n for n in z.namelist() if n.startswith("pkg-"))
    with zstandard.ZstdDecompressor().stream_reader(z.open(pkg)) as stream:
        archive = tarfile.open(fileobj=stream, mode="r|")
        for m in archive:
            if m.name == "Library/bin/msmpi.dll" and m.isfile():
                target.write_bytes(archive.extractfile(m).read())
                break
        else:
            raise RuntimeError("Missing DLL")

