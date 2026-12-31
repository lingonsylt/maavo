#!/usr/bin/env python3
"""Finds places in the compiled GPU code that read a lane which may hold rubbish.

  lane_check.py LLVM_OBJDUMP FILE.co..

v_readlane takes the value of one lane, active or not. The compiler does not know that the other lanes matter: when a branch that only some lanes take is short of registers, it saves a register before the branch and
reloads it inside, and only the active lanes get their value back. So a kernel may read a lane (lane_of() in the kernels) only where all lanes are active, whatever today's register allocation looks like.
This follows the execution mask through every function and reports the other places. Not reported: SGPRs that the compiler keeps in the lanes of a VGPR, and its loops over the active lanes.
Exit status: 0 none, 1 some.
"""
import re
import subprocess
import sys
import tempfile

from kernel_fingerprint import device_elf
from pathlib import Path

INSTRUCTION = re.compile(r"^\s+(\S+)\s*(.*?)\s*// ([0-9A-F]{12}):.*?(?:<\S+?\+0x([0-9a-f]+)>)?$")
SAVE = re.compile(r"s_(\w+?)_saveexec_b32")
SCALAR = re.compile(r"(?:s\d+|vcc_lo|vcc_hi)$")
COMBINES = {"s_and_b32", "s_or_b32", "s_xor_b32", "s_and_not1_b32", "s_or_not1_b32"}


def vgprs(operand):
    m = re.match(r"v(\d+)$|v\[(\d+):(\d+)\]", operand)
    return () if not m else (int(m[1]),) if m[1] else range(int(m[2]), int(m[3]) + 1)


class State:
    """full: all lanes are active. home[s]: whether they are after the mask in s has been added to the execution mask; mask[s]: whether s is a mask of all lanes. first: SGPRs with the number of an active lane.
    saved: VGPRs whose lanes hold SGPRs."""

    def __init__(self, full=True, home=(), mask=(), first=(), saved=()):
        self.full, self.home, self.mask, self.first, self.saved = full, dict(home), dict(mask), set(first), set(saved)

    def copy(self):
        return State(self.full, self.home, self.mask, self.first, self.saved)

    def meet(self, o):
        """What holds on both ways. True if that is less than before."""
        full, first, saved = self.full and o.full, self.first & o.first, self.saved | o.saved
        home, mask = ({k: v for k, v in a.items() if b.get(k) == v} for a, b in ((self.home, o.home), (self.mask, o.mask)))
        new = (full, home, mask, first, saved)
        changed = new != (self.full, self.home, self.mask, self.first, self.saved)
        self.full, self.home, self.mask, self.first, self.saved = new
        return changed

    def put(self, s, home=None, mask=None):
        self.first.discard(s)
        for table, value in ((self.home, home), (self.mask, mask)):
            if value is None:
                table.pop(s, None)
            else:
                table[s] = value

    def step(self, op, args):
        """One instruction. True if it reads a lane that may hold rubbish."""
        if op == "v_readlane_b32":
            bad = not self.full and args[2] not in self.first and vgprs(args[1])[0] not in self.saved
            self.put(args[0])
            return bad
        if op == "v_writelane_b32":
            self.saved.update(vgprs(args[0]))
            return False
        save = SAVE.match(op)
        if save:
            to, by, before = args[0], args[1], self.full
            home = self.home.get(by)
            if save[1] == "or":                          # the lanes of the first part come back: all of the branch
                self.full = before or bool(home)
            elif by != "-1":
                self.full = False
            self.put(to, home if save[1] in ("or", "and_not1") and home is not None else before, before)
        elif args and args[0] == "exec_lo":
            other = [a for a in args[1:] if a != "exec_lo"]
            if op == "s_mov_b32":
                self.full = other == ["-1"] or bool(other and self.mask.get(other[0]))
            elif op == "s_or_b32":
                self.full = self.full or len(other) == 1 and bool(self.home.get(other[0]))
            else:
                self.full = False
        elif op.startswith("v_cmpx"):
            self.full = False
        elif args and op.startswith("s_") and SCALAR.match(args[0]):
            source = args[1] if len(args) > 1 else ""
            if op == "s_mov_b32":
                if source == "exec_lo":
                    self.put(args[0], self.full, self.full)
                elif source == "0":                      # the lanes that have left a loop, none so far
                    self.put(args[0], self.full)
                else:
                    self.put(args[0], self.home.get(source), self.mask.get(source))
            elif op in COMBINES:
                homes = {self.home[a] for a in args[1:] if a in self.home}
                self.put(args[0], homes.pop() if len(homes) == 1 else None)
            else:
                self.put(args[0])
                if op == "s_ctz_i32_b32":
                    self.first.add(args[0])
        elif args and op.startswith(("v_", "ds_", "global_", "scratch_", "flat_")):
            for a in args[: 2 if "::" in op else 1]:
                self.saved.difference_update(vgprs(a))
            if SCALAR.match(args[0]):
                self.put(args[0])
        return False


def check(code):
    """code: [(address, operation, operands, address of the branch target or None)] of a function. The addresses of the bad reads."""
    index = {c[0]: i for i, c in enumerate(code)}
    starts = {0} | {index[c[3]] for c in code if c[3] in index}
    starts |= {i + 1 for i, c in enumerate(code[:-1]) if c[1].startswith(("s_branch", "s_cbranch", "s_setpc", "s_endpgm"))}
    order = sorted(starts)
    end = dict(zip(order, order[1:] + [len(code)]))
    at, work, bad = {0: State()}, [0], set()
    while work:
        block = work.pop()
        state = at[block].copy()
        for i in range(block, end[block]):
            address, op, args, target = code[i]
            (bad.add if state.step(op, args) else bad.discard)(address)
        to = []
        if op.startswith(("s_branch", "s_cbranch")) and target in index:
            to.append(index[target])
        if not op.startswith(("s_branch", "s_setpc", "s_endpgm")) and end[block] < len(code):
            to.append(end[block])
        for t in to:
            if t not in at:
                at[t] = state.copy()
                work.append(t)
            elif at[t].meet(state):
                work.append(t)
    return sorted(bad)


def functions(listing):
    name, start, code = None, 0, []
    for line in listing:
        head = re.match(r"([0-9a-f]{16}) <(\S+)>:$", line)
        if head:
            if code:
                yield name, code
            start, name, code = int(head[1], 16), head[2], []
            continue
        m = INSTRUCTION.match(line)
        if m:
            args = [a.strip() for a in re.split(r",\s*(?![^\[]*\])", m[2].split("::")[0])] if m[2] else []
            code.append((int(m[3], 16), re.sub(r"_e(32|64)$", "", m[1]), args, start + int(m[4], 16) if m[4] else None))
    if code:
        yield name, code


def main(argv):
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    count = 0
    for path in map(Path, argv[2:]):
        with tempfile.NamedTemporaryFile(suffix=".elf") as f:
            f.write(device_elf(path))
            f.flush()
            text = subprocess.run([argv[1], "-d", "--mcpu=gfx1101", f.name], check=True, capture_output=True, text=True).stdout
        for name, code in functions(text.splitlines()):
            bad = check(code)
            count += len(bad)
            if bad:
                print(f"{path.stem}: {name}: {len(bad)} reads of a lane where not all lanes are active, at {' '.join(f'{b:x}' for b in bad[:8])}")
    print(f"{len(argv) - 2} code objects, {count} bad reads")
    return int(count > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
