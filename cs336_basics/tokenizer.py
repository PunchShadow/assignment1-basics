
# Special tokens put at 256
def init_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}

    for index in range(256):
        vocab[index] = bytes([index])
    
    for token in special_tokens:
        # Check if the token is already in the vocab
        if token in vocab:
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
    try:
        vocab4 = init_vocab(["<s>", "<s>"])
    except ValueError as e:
        assert str(e) == "Token <s> is already in the vocab", "Error is not correct"
    # T5: Inset 'A' as a special token
    try:
        vocab5 = init_vocab(["A"])
    except ValueError as e:
        assert str(e) == "Token A is already in the vocab", "Error is not correct"
    # T6: special token is '牛'
    try:    
        vocab6 = init_vocab(["牛"])
    except ValueError as e:
        assert str(e) == "Token 牛 is already in the vocab", "Error is not correct"
    # T7: Check all bytes are in the vocab
    for i in range(256):
        vocab7 = init_vocab([])
        try:
            assert i in vocab7, "Byte {i} is not in the vocab"
        except AssertionError as e:
            assert str(e) == "Byte {i} is not in the vocab", "Error is not correct"


# Test init_vocab
if __name__ == '__main__':
    validate_init_vocab()