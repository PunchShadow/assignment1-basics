import pytest

# Special tokens put at 256
def init_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}

    for index in range(256):
        vocab[index] = bytes([index])
    
    for token in special_tokens:
        # Check if the token is already in the vocab
        if token.encode("utf-8") in vocab.values():
            raise ValueError(f"Token {token} is already in the vocab")
        vocab[len(vocab)] = token.encode("utf-8")
    
    return vocab


def validate_init_vocab() -> None:
    # T1: No special tokens are in the vocab
    vocab1 = init_vocab([])
    assert len(vocab1) == 256, "Vocab size is not 256"
    # T2: 1 special token is in the vocab
    vocab2 = init_vocab(["<s>"])
    assert len(vocab2) == 257, "Vocab size is not 257"
    # T3 four different special tokens are in the vocab
    vocab3 = init_vocab(["<s>", "</s>", "<pad>", "<unk>"])
    assert len(vocab3) == 260, "Vocab size is not 258"
    # T4: repeated special tokens are in the vocab
    with pytest.raises(ValueError):
        vocab4 = init_vocab(["<s>", "<s>"])
    # T5: Inset 'A' as a special token
    with pytest.raises(ValueError):
        vocab5 = init_vocab(["A"])
    # T6: special token is '牛'
    vocab6 = init_vocab(["牛"])
    assert len(vocab6) == 257, "Vocab size is not 257"
    assert vocab6[256] == "牛".encode("utf-8"), "Special token is not '牛'"


    # T7: Check all bytes are in the vocab
    vocab7 = init_vocab([])
    for i in range(256):
        assert bytes([i]) in vocab7.values(), "Byte {i} is not in the vocab"


# Test init_vocab
if __name__ == '__main__':
    validate_init_vocab()