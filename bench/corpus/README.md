# bench/corpus: fixed parity corpus (task M0.1)

Do not edit or regenerate these files after they are committed; the sha256 values in MANIFEST.tsv are the reference.
`scripts/bench/build_corpus.py` documents how they were made (sources are not in git: ref/deps/corpus_src/).

| file | content | source and license | bytes | Qwen4 tokens (llama-tokenize, UD-IQ4_XS vocab) |
|---|---|---|---|---|
| prose_en.txt | English prose, Pride and Prejudice, chapters 1 onward | Project Gutenberg 1342, public domain | 50638 | 11673 |
| code_cpp.txt | C++17, eight files of src/core of this repository | own code | 21968 | 6665 |
| code_py.txt | Python, excerpts of gguf_reader.py and quants.py | llama.cpp gguf-py, MIT (notice kept in the file) | 17970 | 4807 |
| text_de.txt | German verse, Goethe, Faust I from "Zueignung" | Project Gutenberg 2229, public domain | 22078 | 6571 |
| text_zh.txt | Chinese (traditional) prose, Hong Lou Meng chapter 1 | Project Gutenberg 24264, public domain | 23318 | 6721 |
| text_sv.txt | Swedish prose, Strindberg, Roda rummet (1879) | Project Gutenberg 57052, public domain | 19463 | 5793 |
| parity_all.txt | the six files above concatenated in that order | | 155435 | 42230 (whole file; this vocab adds no BOS) |

Per-file token counts were measured separately; they happen to sum exactly to the whole-file count (no boundary merges).
`MANIFEST.tsv` gives the byte offset of every part inside parity_all.txt, so an engine can map tokens back to domains.
`greedy/*.txt` are eight fixed prompts (English x2, C++, Python, math, German, Chinese, Swedish) for the 64-token greedy reference; they are raw text continuations (no chat template).

Reference logits size (llama-perplexity --kl-divergence-base, ctx 4096): the file stores, for every scored token, one uint16 per vocabulary entry
(plus 4): (2*((248320+1)/2)+4) * 2 bytes = 496,648 bytes per token. Only the second half of each 4096-token chunk is scored (2047 tokens).
42230 tokens give 10 chunks (the last partial chunk is dropped), so 10 x 2047 x 496,648 = about 10.17 GB per model, plus a small header and the token list.
Use `--chunks N` in ref_logits.sh to cap it (N chunks = N x 1.02 GB).
