import pytest
import regex as re
import tiktoken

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



def init_frequency_dict(input_text: str,special_tokens: list[str]) -> dict[str, int]:
    frequency_dict: dict[str, int] = {}
    pat = r"'(?:m|s|t|d|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\p{L}\p{N}\s]+|\s+(?!\S)|\s+"

    text_segments = []
    if len(special_tokens) > 0:
        special_tokens_pattern = r"|".join(re.escape(token) for token in special_tokens)
        text_segments = re.split(r"(" + special_tokens_pattern + r")", input_text)
    else:
        text_segments = [input_text]
    
    for text_segment in text_segments:
        if text_segment in special_tokens:
            continue
        for match in re.finditer(pat, text_segment):
            token = match.group()
            if token in frequency_dict:
                frequency_dict[token] += 1
            else:
                frequency_dict[token] = 1

    return frequency_dict


def validate_init_frequency_dict() -> None:
    # Special tokens for GPT-2
    special_tokens = ["<|endoftext|>"]
    # T1: Basic text
    str1 = "hello world"
    freq1 = init_frequency_dict(str1, special_tokens)
    assert freq1 == {"hello": 1, " world": 1}, "Frequency dictionary is not correct in T1"

    # T2: Repeated pre-tokens
    str2 = "cat cat cat"
    freq2 = init_frequency_dict(str2, special_tokens)
    assert freq2 == {"cat": 1, " cat": 2}, "Frequency dictionary is not correct in T2"

    # T3: Letters & numbers
    str3 = "GPU2026"
    freq3 = init_frequency_dict(str3, special_tokens)
    assert freq3 == {"GPU": 1, "2026": 1}, "Frequency dictionary is not correct in T3"

    # T4: Unicode & Symbols
    str4 = "牛🐮!"
    freq4 = init_frequency_dict(str4, special_tokens)
    assert freq4 == {"牛": 1, "🐮!": 1}, "Frequency dictionary is not correct in T4"

    # T5: Special token boundary
    str5 = "cat<|endoftext|>dog"
    freq5 = init_frequency_dict(str5, special_tokens)
    assert freq5 == {"cat": 1, "dog": 1}, "Frequency dictionary is not correct in T5"

    # T6: Consecutive special tokens
    str6 = "cat<|endoftext|><|endoftext|>dog"
    freq6 = init_frequency_dict(str6, special_tokens)
    assert freq6 == {"cat": 1, "dog": 1}, "Frequency dictionary is not correct in T6"

    # T7: Only special tokens
    str7 = "<|endoftext|><|endoftext|><|endoftext|>"
    freq7 = init_frequency_dict(str7, special_tokens)
    assert freq7 == {}, "Frequency dictionary is not correct in T7"

    # T8: empty string
    str8 = ""
    freq8 = init_frequency_dict(str8, special_tokens)
    assert freq8 == {}, "Frequency dictionary is not correct in T8"

    # T9: multiple spaces
    str9 = "cat  dog"
    freq9 = init_frequency_dict(str9, special_tokens)
    assert freq9 == {"cat": 1, " dog": 1, " ": 1}, "Frequency dictionary is not correct in T9"

    # T10: Different special tokens
    special_tokens2 = ["<pad>"]
    str10 = "cat<pad>dog"
    freq10 = init_frequency_dict(str10, special_tokens2)
    assert freq10 == {"cat": 1, "dog": 1}, "Frequency dictionary is not correct in T10"
    
    # T11: Two different special tokens
    special_tokens3 = ["<pad>", "<unk>"]
    str11 = "cat<pad>dog<unk>cat"
    freq11 = init_frequency_dict(str11, special_tokens3)
    assert freq11 == {"cat": 2, "dog": 1}, "Frequency dictionary is not correct in T11"

    # T12: Different special tokens and multiple spaces
    special_tokens4 = ["[A+B]"]
    str12 = "cat[A+B]dog"
    freq12 = init_frequency_dict(str12, special_tokens4)
    assert freq12 == {"cat": 1, "dog": 1}, "Frequency dictionary is not correct in T12"

    # T13: Empty special tokens
    special_tokens5 = []
    str13 = "cat dog"
    freq13 = init_frequency_dict(str13, special_tokens5)
    assert freq13 == {"cat": 1, " dog": 1}, "Frequency dictionary is not correct in T13"

# Test init_vocab
if __name__ == '__main__':
    validate_init_vocab()
    validate_init_frequency_dict()