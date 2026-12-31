// How the memory instructions of a function use the caches of the card.
//
// A pass reads its weights once, and more of them than any cache holds. Kept, they only push out what is needed again. Two bits of a load or store say so:
//   slc   L2 (4 MB) gives up the line before others. Not for lines that several waves or steps read: they would come from memory each time.
//   dlc   the line does not go into the Infinity Cache (64 MB).
// The compiler sets them in no way that leaves the choice. So CACHE_POLICY puts a comment into the assembly text, and the build adds the bits to every global load ("load ...") or store
// ("store ...") of the function that holds it (cmake/cache_policy.cmake). They change the time a function takes and nothing else.
#pragma once
#define CACHE_POLICY(what) asm volatile("; cache policy: " what)
