# stb_image

Decoder for the PNG and JPEG images of chat requests (task M11.3a). Unmodified copy, used only by `src/server/stb_image.cpp`.

- Source: https://github.com/nothings/stb, commit `593e3c23f6853a141e304628fa5f71e13a781013` (2026-12-07, branch `dev`; the file still calls itself v2.34)
- `stb_image.h`: sha256 `ed86a8575c23654010e71cf169ed2102fb25756d02512e245969462f14aa5ed1`
- `LICENSE`: sha256 `eb36e45c704dd0b59730115523e089b051852625b4db0a6fe76c991900af20e7` (public domain or MIT, your choice)

Do not replace it with v2.31 to v2.34 from `master` (`1da9ade`, 2026-11-19): since commit `3f9200a` those lose the last blocks of
progressive JPEG files and refuse some valid ones. `f602184` on `dev` fixes that. The test `srv_img_progressive_jpeg_is_exact` checks it.

The project's README asks that AI agents open no issues, pull requests or emails there.
