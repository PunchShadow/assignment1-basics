
# Special tokens put at 256
def init_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}

    for index in range(256):
        vocab[index] = bytes([index])
    
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    
    return vocab


# Test init_vocab
if __name__ == '__main__':
    special_tokens = ["<s>", "</s>", "<pad>", "<unk>"]
    vocab = init_vocab(special_tokens)
    print(f'Vocab size: {len(vocab)}')
    # Validate the vocab is unique
    assert len(vocab) == len(set(vocab.values())), "Vocab is not unique"
    # Validate the vocab is in order
    assert list(vocab.values()) == sorted(vocab.values()), "Vocab is not in order"
    # Validate the vocab is in order
    assert list(vocab.keys()) == list(range(len(vocab))), "Vocab is not in order"
    # Validate the vocab is in order