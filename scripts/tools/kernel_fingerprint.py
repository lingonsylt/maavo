#!/usr/bin/env python3
"""Tells whether the compiled GPU code of an engine changed.

  kernel_fingerprint.py check  BUILD_DIR ENGINE   compare BUILD_DIR/hip/*.co with src/models/ENGINE/kernels.sha256 (ctest: kernels_unchanged_<engine>)
  kernel_fingerprint.py update BUILD_DIR ENGINE   write that file. Only after the changed kernels passed the engine's speed and quality tests (docs/RUNBOOK_tests.md)
  kernel_fingerprint.py diff   HIP_DIR_A HIP_DIR_B   compare the code objects of two builds

Compared are the machine code and the constants (.text and .rodata, which holds the kernel descriptors): file names and paths in the other sections do not count.
Exit status: 0 the same, 1 different, 77 unavailable (the build used another compiler than the recorded one, so nothing can be said).
"""
import hashlib
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"


def device_elf(path):
    data = path.read_bytes()
    if not data.startswith(BUNDLE):
        sys.exit(f"unavailable: {path} is not an uncompressed offload bundle")
    count, = struct.unpack_from("<Q", data, len(BUNDLE))
    pos = len(BUNDLE) + 8
    for _ in range(count):
        offset, size, length = struct.unpack_from("<QQQ", data, pos)
        name = data[pos + 24:pos + 24 + length]
        pos += 24 + length
        if size and name.startswith(b"hip"):
            return data[offset:offset + size]
    sys.exit(f"unavailable: {path} has no device code")


def sections(elf):
    table, = struct.unpack_from("<Q", elf, 40)
    size, count, names = struct.unpack_from("<HHH", elf, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", elf, table + i * size) for i in range(count)]
    strings = elf[headers[names][4]:]
    return {strings[h[0]:strings.index(b"\0", h[0])].decode(): elf[h[4]:h[4] + h[5]] for h in headers if h[1] != 8}


def fingerprint(path):
    s = sections(device_elf(path))
    digest = hashlib.sha256()
    for name in (".text", ".rodata"):
        body = s.get(name, b"")
        digest.update(struct.pack("<Q", len(body)) + body)
    compiler = next((c.decode() for c in s[".comment"].split(b"\0") if c.startswith(b"AMD clang")), "unknown compiler")
    return digest.hexdigest(), compiler


def fingerprints(paths):
    paths = list(paths)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing or not paths:
        sys.exit("unavailable: no code object " + (", ".join(missing) or "found"))
    found = {p.stem: fingerprint(p) for p in paths}
    compilers = {c for _, c in found.values()}
    if len(compilers) != 1:
        sys.exit("unavailable: the code objects come from different compilers: " + "; ".join(sorted(compilers)))
    return {k: v for k, (v, _) in found.items()}, compilers.pop()


def compare(old, new):
    changed = sorted(k for k in old.keys() & new.keys() if old[k] != new[k])
    gone, added = sorted(old.keys() - new.keys()), sorted(new.keys() - old.keys())
    for label, names in (("changed", changed), ("missing", gone), ("new", added)):
        if names:
            print(f"{label}: {' '.join(names)}")
    print(f"{len(old.keys() & new.keys()) - len(changed)} code objects identical, {len(changed)} changed, {len(gone)} missing, {len(added)} new")
    return bool(changed or gone or added)


def engine_build(build, engine):
    registry = build / "hip" / f"registry_{engine}.cpp"
    if not registry.is_file():
        sys.exit(f"unavailable: {registry} does not exist (configure with MAAVO_GPU=ON)")
    names = re.findall(r"&maavo_code_(\w+)", registry.read_text())
    return fingerprints(build / "hip" / f"{n}.co" for n in names)


def main(argv):
    if len(argv) != 4 or argv[1] not in ("check", "update", "diff"):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[1] == "diff":
        a, ca = fingerprints(sorted(Path(argv[2]).glob("*.co")))
        b, cb = fingerprints(sorted(Path(argv[3]).glob("*.co")))
        if ca != cb:
            print(f"note: different compilers: {ca} / {cb}")
        return int(compare(a, b))
    record = ROOT / "src" / "models" / argv[3] / "kernels.sha256"
    new, compiler = engine_build(Path(argv[2]), argv[3])
    if argv[1] == "update":
        lines = [f"# Compiled GPU code of the {argv[3]} engine: scripts/tools/kernel_fingerprint.py", f"# {compiler}"]
        record.write_text("\n".join(lines + [f"{new[k]}  {k}" for k in sorted(new)]) + "\n")
        print(f"{record}: {len(new)} code objects")
        return 0
    if not record.is_file():
        print(f"unavailable: {record} does not exist")
        return 77
    lines = record.read_text().splitlines()
    if lines[1] != f"# {compiler}":
        print(f"unavailable: recorded with '{lines[1][2:]}', built with '{compiler}'")
        return 77
    old = {name: digest for digest, name in (line.split() for line in lines[2:] if line)}
    if not compare(old, new):
        return 0
    print(f"The GPU code of {argv[3]} is not what was measured. If that is intended: pass the speed and quality tests, then run\n  {argv[0]} update {argv[2]} {argv[3]}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
