# GitHub releases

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

The reviewer pushes the accepted commit and workflow first. Check the target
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
