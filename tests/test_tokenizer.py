from moe_lm.tokenizer import BPETokenizer


def test_bpe_tokenizer_gpt2():
    tokenizer = BPETokenizer("gpt2")
    assert tokenizer.vocab_size == 50257
    assert tokenizer.padded_vocab_size(64) == 50304

    text = "Title: Sparse Mixture of Experts for Language Modeling"
    encoded = tokenizer.encode(text)
    assert isinstance(encoded, list)
    assert len(encoded) > 0
    assert all(isinstance(tok, int) for tok in encoded)
    assert tokenizer.decode(encoded) == text


def test_bpe_tokenizer_cl100k():
    tokenizer = BPETokenizer("cl100k_base")
    assert tokenizer.vocab_size == 100277

    text = "Testing cl100k_base roundtrip."
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bpe_tokenizer_allows_special_token_literals():
    tokenizer = BPETokenizer("gpt2")
    text = "Paper mentioning <|endoftext|> as plain text."
    tokens = tokenizer.encode(text)
    assert tokenizer.decode(tokens) == text
