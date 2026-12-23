# maavo

maavo runs Qwen4-35B-A3B on a single Radeon RX 7800 XT, with a context of
131,344 tokens. It is a local server with an OpenAI-compatible and an
Anthropic-compatible API, and it accepts text and images. The engine is written
for this one card and this one model.

## What you need

| | |
|---|---|
| Graphics card | Radeon RX 7800 XT (16 GB) |
| Processor | AMD Zen 4 or newer (Ryzen 7000 or later) |
| Memory | 32 GB, with 21,168 MiB available when maavo starts |
| Disk | 34.5 GB for the model, 1.5 GB for the ROCm runtime and up to 16 GiB for saved sessions while it runs |
| System | Linux with systemd and glibc 2.38 or newer, such as Ubuntu 24.04 or CachyOS |
| Packages | bash, curl, unzip, flock (in util-linux) and libatomic (`libatomic1` on Debian and Ubuntu) |

It is developed on a Ryzen 5 7600X with CachyOS. There is no Windows version yet.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/lingonsylt/maavo/main/install.sh | sh
```

The installer checks your computer first and changes nothing if something is
missing. It then installs maavo and AMD's ROCm runtime in your home folder,
without sudo, and asks before it downloads the model.

If a checkout requires authentication, sign in with the [GitHub CLI](https://cli.github.com) and run

```bash
gh api repos/lingonsylt/maavo/contents/install.sh -H 'Accept: application/vnd.github.raw' | sh
```

To pass options, put them after `sh -s --`:

```bash
curl -fsSL https://raw.githubusercontent.com/lingonsylt/maavo/main/install.sh | sh -s -- --with-model
```

| Option | Effect |
|---|---|
| `--check` | only check this computer |
| `--with-model` | download the model without asking |
| `--no-model` | skip the model |
| `--models DIR` | keep the model files in another folder, for example on another disk |
| `--version TAG` | install a given release |
| `--from FILE` | install a release archive you already downloaded |

## Use

```bash
maavo start
```

It prints `Ready` and the address when the model is loaded. If a monitor is
connected to the graphics card, maavo keeps some VRAM free for your desktop.
Without a monitor it uses nearly all of it and runs faster.

| Command | Effect |
|---|---|
| `maavo stop` | stop the server and free the memory |
| `maavo restart` | restart it, for example after an update |
| `maavo status` | show whether it runs and how much VRAM is free |
| `maavo logs` | follow the log |
| `maavo help` | list all commands |

maavo does not start by itself when you log in.

Try it:

```bash
curl http://127.0.0.1:8081/v1/chat/completions \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello!"}]}'
```

In your own programs, use these settings:

| Setting | Value |
|---|---|
| OpenAI base URL | `http://127.0.0.1:8081/v1` |
| Anthropic base URL | `http://127.0.0.1:8081` |
| Model | `auto` |
| API key | anything |

The server only accepts connections from your own computer. It answers one
request at a time and queues the rest.

## Update

Run the install command again, then `maavo restart`. The model is not
downloaded again.

## Uninstall

Run `maavo stop`, then delete these:

- `~/.local/share/maavo` (programs and model)
- `~/.local/opt/rocm-sdk-7.13` (ROCm runtime)
- `~/.cache/maavo` (saved sessions)
- `~/.local/bin/maavo`

If you used `--models DIR`, delete that folder too.

## If something goes wrong

- **The model download stopped.** Run the install command again. It continues
  where it stopped.
- **`maavo: command not found`.** `~/.local/bin` is not in your `PATH`. Add it,
  or type `~/.local/bin/maavo`.
- **No access to `/dev/kfd`.** Run `sudo usermod -aG render,video $USER`, then
  log out and in again.
- **`libatomic.so.1` not found.** Install `libatomic1` (Debian, Ubuntu) or
  `libatomic` (Fedora), then run the install command again.
- **The release is "older than this installer".** The installer needs a release
  newer than v0.1.0-rc.2.
- **maavo stops while starting.** `maavo start` shows the end of the log. A
  common cause is too little free memory, so close other programs and try again.

## Build from source

This needs CMake, a C++20 compiler and the ROCm 7.13 SDK. The first command
installs the SDK in `~/.local/opt/rocm-sdk-7.13`; skip it if you have it.

```bash
scripts/release/install-rocm.sh
cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release -DMAAVO_GPU=ON \
  -DMAAVO_REF_MARCH=znver4 -DMAAVO_ROCM=$HOME/.local/opt/rocm-sdk-7.13
cmake --build build_release -j4
```

## More documentation

- [Server runbook](docs/RUNBOOK_server.md): API details, images and limits
- [Releases](docs/RELEASES.md): manual download and how to publish a release
- [Tests](docs/RUNBOOK_tests.md)
- [Dashboard](docs/RUNBOOK_dashboard.md)

## Development

See [Contributing](CONTRIBUTING.md) for the CPU build, testing and developer guides.
