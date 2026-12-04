"""Exact and near-duplicate detection with MinHash."""

from __future__ import annotations

import hashlib
import re

from datasketch import MinHash, MinHashLSH

NUM_PERM = 128
SHINGLE = 5


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def exact_key(text: str) -> str:
    return hashlib.sha1(" ".join(_words(text)).encode()).hexdigest()


def minhash(text: str, shingle: int = SHINGLE) -> MinHash:
    words = _words(text)
    shingles = {" ".join(words[i:i + shingle]) for i in range(max(1, len(words) - shingle + 1))}
    m = MinHash(num_perm=NUM_PERM)
    for s in shingles:
        m.update(s.encode())
    return m


class NearDuplicateIndex:
    """Keeps the first occurrence; ``add`` returns False for (near) duplicates."""

    def __init__(self, threshold: float = 0.8, shingle: int = SHINGLE):
        self._lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
        self._exact: set[str] = set()
        self._shingle = shingle  # word n-grams: 5 for passages, 2 for short queries

    def is_duplicate(self, text: str) -> bool:
        return exact_key(text) in self._exact or bool(self._lsh.query(minhash(text, self._shingle)))

    def add(self, key: str, text: str) -> bool:
        if self.is_duplicate(text):
            return False
        self._exact.add(exact_key(text))
        self._lsh.insert(key, minhash(text, self._shingle))
        return True
