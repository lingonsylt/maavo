# maavo for Linux

This build targets the Ryzen 5 7600X (Zen 4), Radeon RX 7800 XT (gfx1101)
and 32 GB RAM on CachyOS. It includes the compiled GPU kernels. It requires
an AMD driver with GPU access and the ROCm 7.13 userspace runtime.

## Install with one command

```bash
curl -fsSL https://raw.githubusercontent.com/lingonsylt/maavo/main/install.sh | sh
maavo start
```

The installer checks the computer, puts maavo and the ROCm runtime in your
home folder (no sudo) and asks before it downloads the model (34.5 GB). Run it
again to update or to continue an interrupted download. For its options append
`-s -- --help` to the first line. It needs bash, curl, unzip, flock and
libatomic.

With a monitor connected to the graphics card, `maavo start` keeps VRAM free
for the desktop. Without one it uses nearly all of it. `maavo help` lists the
other commands.

Everything is in `~/.local/share/maavo` (programs and model),
`~/.local/opt/rocm-sdk-7.13`, `~/.cache/maavo` and the link
`~/.local/bin/maavo`. To uninstall, run `maavo stop` and delete those.

## Start the server by hand

1. If you already have the project SDK in `~/.local/opt/rocm-sdk-7.13`,
   skip installation. For another location, export `MAAVO_ROCM` pointing
   at the directory containing `lib/libamdhip64.so.7`. Otherwise run
   `./install-rocm.sh` here. It uses curl, sha256sum and unzip, checks the
   AMD download, and installs into your home directory without sudo.
2. Place both Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF shards together.
   Model files are separate downloads. Leave the GPU free for maavo.
3. From the extracted directory, pass the path to the first shard.

```bash
./serve.sh /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

Check readiness in another terminal with `curl -fsS http://127.0.0.1:8081/health`.
The OpenAI base URL is `http://127.0.0.1:8081/v1` and the model name is
`auto`. The server binds to loopback. Use Ctrl+C to stop it. Started this way
it leaves only 512 MiB of VRAM free. With a monitor on the graphics card,
append `--vram-room 3072 --wgs 52`: the expert cache then leaves 3072 MiB free
and gives memory back when other programs need it.

If `mtp-Qwen4-35B-A3B-Q4_K.gguf` (folder MTP of the same Hugging Face
repository) is next to the model, it is used for drafting.

The launcher waits for the maavo GPU lock and enables adaptive speculation,
prefix reuse and four sessions. Expert slots fill on demand. To seed them
from your own profile, append `--cache-profile /path/to/profile.bin`.

For direct use of `maavo-run` or `maavo-server`, set the library path in
your shell and run from this directory so the draft vocabulary is available.

```bash
export LD_LIBRARY_PATH="${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./doctor --dry-run
```

The archive also contains maavo-inspect, maavo-pack and maavo-tokenize.
BUILD.txt identifies the source commit. THIRD_PARTY.txt contains the
third-party notices.
