# GitHub releases

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/lingonsylt/maavo/main/install.sh | sh
```

[install.sh](../install.sh) checks the hardware, installs the newest release and
the ROCm runtime in the home folder, offers the model download and links the
`maavo` command. `--help` lists its options.

- **This works for everyone only when the repository is public.** While it is
  private, people with access can use the GitHub CLI, which the installer then
  also uses for the release:
  `gh api repos/lingonsylt/maavo/contents/install.sh -H 'Accept: application/vnd.github.raw' | sh`
- It needs a release made after 2026-12-22. v0.1.0-rc.2 and older do not
  contain the `maavo` launcher and are refused.
- The model files are pinned by revision and sha256 in install.sh, because
  Unsloth replaced the tested UD-IQ4_XS file under the same name. Change the
  pins only after the engine passed its checks on the new file.
- Linux only. The Windows platform layer has no file mapping and no sockets
  yet, and the GPU build is off there, so there is nothing to install.

## Download by hand

Download the Linux archive from [Releases](https://github.com/lingonsylt/maavo/releases). Save the
`.tar.gz` and `SHA256SUMS` from the same release into an empty directory.

```bash
sha256sum -c SHA256SUMS && tar -xzf maavo-*.tar.gz
```

Follow [the packaged README](../scripts/release/README.md) to start the
server. GitHub's automatic source archives contain no executables.

## Test without publishing

Once the workflow is on main, open [Actions → Release](https://github.com/lingonsylt/maavo/actions/workflows/release.yml),
choose **Run workflow** and select a ref. Download the artifact from that run
within seven days and unzip it before checking the checksum. Manual runs
never publish, even when run against a tag.

## Publish a reviewed commit

After release approval, push the reviewed commit and workflow. Check the target
machine's GPU correctness results for that commit before tagging. Hosted CI
runs CPU tests on the runner's instruction set, compiles the Zen 4 programs
and gfx1101 kernels offline and checks the extracted package's dependencies.
It cannot validate inference or performance on the RX 7800 XT.

Use a new version each time. For example, from a checkout of the reviewed commit,

```bash
git tag -a v0.1.0-rc.1 -m 'maavo v0.1.0-rc.1'
git push origin refs/tags/v0.1.0-rc.1
```

- `vMAJOR.MINOR.PATCH` publishes a stable release.
- Suffixes `-alpha.N`, `-beta.N` and `-rc.N` publish prereleases without
  replacing Latest. Numeric components have no leading zeros.
- Branch pushes do nothing. Other tags starting with v fail validation.
- Only the publishing job gets write access via GitHub's built-in token.
  It checks the tag again and creates the release with generated notes and
  both assets. It does not replace existing releases.

If an upload fails, inspect Releases for an incomplete draft before retrying.
Remove only the failed draft after verifying its tag and contents. Re-run
the workflow for a transient failure. For code changes, use a new tag.
