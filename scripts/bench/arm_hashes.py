"""Record a timing arm's executable, build code objects and effective overrides."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def hashes(binary, env):
    exe = Path(shutil.which(binary, path=env.get("PATH")) or binary).resolve(strict=True)
    objects = sorted((exe.parent / "hip").glob("*.co"))
    if not objects:
        raise FileNotFoundError(f"no code objects beside {exe} in hip/")
    files = {"exe": exe, **{p.name: p for p in objects}}
    files.update({k: Path(v) for k, v in env.items() if k.startswith("MAAVO_CODE_")})
    result = {}
    for key, path in files.items():
        with path.open("rb") as f:
            result[key] = {"path": str(path.resolve()), "sha256": hashlib.file_digest(f, "sha256").hexdigest()}
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(hashes(sys.argv[1], os.environ), sort_keys=True))
    except OSError as error:
        sys.exit(f"unavailable: {error}")
