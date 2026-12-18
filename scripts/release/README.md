# maavo for Linux

This build targets the Ryzen 5 7600X (Zen 4), Radeon RX 7800 XT (gfx1101)
and 32 GB RAM on CachyOS. It includes the compiled GPU kernels. It requires
an AMD driver with GPU access and the ROCm 7.13 userspace runtime.

## Start the server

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
The OpenAI base URL is `http://127.0.0.1:8081/v1` and the model ID is
`qwen4-35b-a3b`. The server binds to loopback. Use Ctrl+C to stop it.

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
