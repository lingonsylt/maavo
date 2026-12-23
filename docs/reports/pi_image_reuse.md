# Repeated screenshots in Maavo, 2026-12-23

`MAAVO_IMAGE_REUSE=1` enables an optional cache of CPU preprocessing results in one HTTP server. The default is off. See the [runbook](../RUNBOOK_server.md#short-follow-ups-and-repeated-screenshots).

## What the server keeps

The engine can reuse an encoded image, yet the server still has to turn an incoming image into pixels and a content ID on every request. On an exact match of the complete base64 text, the server can skip decoding, orientation, resizing, normalization and hashing. It reuses the successful result including dimensions and EXIF status. The placement and note for the current request are built again. Validation of the request and its image count, cancellation checks, context accounting and the engine's image checks still apply.

The cache holds up to 16 entries and 64 MiB of base64 and pixel payload in RAM. At the largest image sizes only two images fit: the chart measured below takes 25,509,624 bytes. Later ones are processed again on every request. The engine's encoded rows have a separate budget. Requests share immutable pixels, including after eviction. Interleaved requests share the decode lock per image. The cache protects entries used since the most recent request started processing images, so a sequence larger than the budget can still hit on its first pages. Interleaving can reduce hits.

Enable this only when all clients are trusted. A successful image can outlive a disconnected or rejected request. The server may retain its text and pixels until shutdown, and another session can observe a cache hit. Text-only requests return before this code.

## Measurement

[MEASURED] The headless paired replay in `bench/results/pi23/image1` used the same executable in both arms (SHA-256 `1ceaf30ef9b01349ad5688d9c4c19b17dd9b6901b7640a596e8c21831c7d4128`). The small workspace was off in both arms. The timing was not repeated on the final build. Each process received the same four requests, including a 1,792 × 1,184 chart attached after the first tool result. The peak logged load was 2.13. The full replies, including tool arguments, token hashes and decode round counts matched.

The chart was encoded once in each process. The two repeats needed no image encoding in either arm. With reuse enabled both repeats hit, the payload occupied 25,509,624 bytes, and decode and resize each took zero logged time. The table sums wait, decode, resize and reuse in ms from the timing lines.

| Request | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| First chart | 17.219 | 17.321 | 17.763 | 17.512 |
| First repeat | 17.929 | 0.007 | 0.003 | 16.044 |
| Second repeat | 14.464 | 0.004 | 0.003 | 14.827 |

[DERIVED] B minus A for the entire four-turn replay was −0.06402819699906104 and −0.019140024000080302 seconds. The paired 95% t interval was [−0.32675867356209526, 0.24359045256295392] seconds. These two pairs establish that CPU work was skipped. They leave the whole-session speed change unresolved. The result is specific to the chart fixture. It was already aligned to the image grid.

The server image tests cover exact matches and near misses, eviction, oversize entries, both HTTP formats, malformed data, EXIF notes, cancellation and ownership. The GPU image tests cover the separate engine reuse path. See [the workspace report](pi_short_workspace.md) for reproduction.
