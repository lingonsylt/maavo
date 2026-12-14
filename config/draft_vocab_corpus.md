# draft_vocab_corpus.i32

Token ids (little-endian int32) ordered by descending frequency; the first V entries are the reduced MTP draft vocabulary.

Derivation: first 32768 entries of `bench/results/m5.1/rank_corpus.i32` (M5.1). That ranking counts the tokens of the
`bench/corpus` files after the first 2100 tokens of each file (29,632 tokens, 6,411 distinct, details in
`bench/results/m5.1/rank_corpus.i32.json`). Ties and unseen ids are ordered by token id.
Coverage of the counted tokens: 4096 -> 0.921875, 8192 -> 1.0.
