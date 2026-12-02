"""Byte-Pair Encoding (BPE) tokenizer wrapper built on tiktoken."""

import tiktoken


class BPETokenizer:
    """Thin wrapper around tiktoken encodings with tensor-core vocab padding."""

    def __init__(self, encoding_name: str = "gpt2"):
        self.encoding_name = encoding_name
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.encoding.n_vocab

    def padded_vocab_size(self, multiple: int = 64) -> int:
        """Round vocab_size up to the nearest multiple for aligned GPU matmuls."""
        return ((self.vocab_size + multiple - 1) // multiple) * multiple

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, tokens: list[int]) -> str:
        return self.encoding.decode(tokens)
