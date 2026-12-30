import os, struct
import pytest
import regex as re
import tiktoken
import math
import random
import string
from concurrent.futures import ProcessPoolExecutor, as_completed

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

def chunk_boundary_detection(input_path: str, 
                             num_chunks: int, 
                             special_tokens: list[str],
                             buffer_size: int = 4 * 1024) -> list[int]:
    # Assertions
    assert num_chunks > 0, "Number of chunks must be greater than 0"
    assert len(special_tokens) > 0, "Special tokens must be provided"
    assert os.path.exists(input_path), "Input path does not exist"
    assert not any(sp_token == "" for sp_token in special_tokens) , "Special tokens must not be empty"
    assert buffer_size > 0, "Buffer size must be greater than 0"

    boundaries: list[int] = []
    file_size = os.path.getsize(input_path)
    
    if file_size == 0:
        return [0]

    chunk_size = file_size // num_chunks
    longest_special_token_length = max(len(token.encode("utf-8")) for token in special_tokens)

    special_tokens_bytes_list = [token.encode("utf-8") for token in special_tokens]

    # Initialize the nominal boundaries
    for i in range(num_chunks):
        boundaries.append(i * chunk_size)
    boundaries.append(file_size) # Last chunk

    result_boundaries: list[int] = [0]

    # Calibrate the boundaries
    with open(input_path, "rb") as f:
        for i in range(1, num_chunks): # start from the first chunk's end boundary
            if result_boundaries[-1] >= boundaries[i]:
                continue

            end = boundaries[i]
            f.seek(end)
            read_bytes = f.read(buffer_size + longest_special_token_length - 1)
            
            # Use find to find the special token in the read_bytes
            count = 0
            while True and read_bytes != b'':
                # Support multiple special tokens
                idx = math.inf
                for sp_token in special_tokens_bytes_list:
                    idx_ = read_bytes.find(sp_token)
                    if idx_ != -1:
                        idx = min(idx, idx_)
                if idx != -1 and idx != math.inf:
                    result_boundaries.append(min(end + idx + count * buffer_size, file_size))
                    break
                else:
                    # Move to the next buffer
                    count += 1
                    f.seek(end + count * buffer_size) # seek() use the absolute position
                    read_bytes = f.read(buffer_size + longest_special_token_length - 1)
    
    result_boundaries.append(file_size)

    return result_boundaries

def validate_chunk_boundary_detection(boundaries: list[int], input_str: str, special_tokens: list[str], chunk_num: int) -> None:
    # Invariant testing
    encoded_input_str = input_str.encode("utf-8")
    encoded_special_tokens = [sp_token.encode("utf-8") for sp_token in special_tokens]
    assert boundaries[0] == 0, "First boundary should be 0"
    assert boundaries[-1] == len(encoded_input_str), "Last boundary should be the file size"
    assert all(boundaries[i] < boundaries[i + 1] for i in range(len(boundaries) - 1)), "Boundaries should be in order"
    # Each internal boundary should start with alegal special token
    for i in range(1, len(boundaries) - 1):
        assert any(encoded_input_str.startswith(sp_token, boundaries[i], boundaries[i + 1]) for sp_token in encoded_special_tokens), "Internal boundary should start with a legal special token"
    # Chunk number is less than or equal to the number of chunks
    assert len(boundaries) - 1 <= chunk_num, "Chunk number is less than or equal to the number of chunks"
    # Sum of all chunk size should be equal to the input string length
    assert sum(boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)) == len(encoded_input_str), "Sum of all chunk size should be equal to the input string length"


def unit_test_chunk_boundary_detection() -> None:
    # Basic test cases for 7 unit tests
    input_strs = ["", "abcdef", "abc<E>xyz", "abc<E>def<E>ghi", "aaaaaaaa<E>b", "abcdefgh", "abc<E>"]
    chunk_nums = [4, 1, 3, 3, 3, 4, 2]
    expected_boundaries: list[list[int]] = [[0], [0,6], [0,3,9], [0,9,15], [0,8,12], [0,8], [0,3,6]]
    # Save the input_strs to 7 temp files
    for i, input_str in enumerate(input_strs):
        with open(f"temp_{i}.txt", "w") as f:
            f.write(input_str)
    
    # T1: Empty input string
    b1 = chunk_boundary_detection("temp_0.txt", chunk_nums[0], ["<E>"])
    assert b1 == expected_boundaries[0], "Boundary is not correct in T1"
    validate_chunk_boundary_detection(b1, input_strs[0], ["<E>"], chunk_nums[0])
    
    # T2: Single chunk
    b2 = chunk_boundary_detection("temp_1.txt", chunk_nums[1], ["<E>"])
    assert b2 == expected_boundaries[1], "Boundary is not correct in T2"
    validate_chunk_boundary_detection(b2, input_strs[1], ["<E>"], chunk_nums[1])
    # T3: find() return 0
    b3 = chunk_boundary_detection("temp_2.txt", chunk_nums[2], ["<E>"])
    assert b3 == expected_boundaries[2], "Boundary is not correct in T3"
    validate_chunk_boundary_detection(b3, input_strs[2], ["<E>"], chunk_nums[2])
    # T4: Boundary calibration
    b4 = chunk_boundary_detection("temp_3.txt", chunk_nums[3], ["<E>"])
    assert b4 == expected_boundaries[3], "Boundary is not correct in T4"
    validate_chunk_boundary_detection(b4, input_strs[3], ["<E>"], chunk_nums[3])
    # T5: Duplicate boundaries
    b5 = chunk_boundary_detection("temp_4.txt", chunk_nums[4], ["<E>"])
    assert b5 == expected_boundaries[4], "Boundary is not correct in T5"
    validate_chunk_boundary_detection(b5, input_strs[4], ["<E>"], chunk_nums[4])
    # T6: Cannot find any special token
    b6 = chunk_boundary_detection("temp_5.txt", chunk_nums[5], ["<E>"])
    assert b6 == expected_boundaries[5], "Boundary is not correct in T6"
    validate_chunk_boundary_detection(b6, input_strs[5], ["<E>"], chunk_nums[5])
    # T7: Special token at the end of the file
    b7 = chunk_boundary_detection("temp_6.txt", chunk_nums[6], ["<E>"])
    assert b7 == expected_boundaries[6], "Boundary is not correct in T7"
    validate_chunk_boundary_detection(b7, input_strs[6], ["<E>"], chunk_nums[6])
    # Remove the temp files
    for i in range(7):
        os.remove(f"temp_{i}.txt")

    # T8 - T9: buffer search
    # Generate 10,000 bytes of random string
    random_str = "".join(random.choices(string.ascii_letters + string.digits, k=10000))
    # Modify position 9095 to "<E>"
    random_str = random_str[:9095] + "<E>" + random_str[9098:]
    with open("temp_8.txt", "w") as f:
        f.write(random_str)
    b8 = chunk_boundary_detection("temp_8.txt", 2, ["<E>"])
    assert len(random_str) == 10000, "Random string is not 10,000 bytes"
    assert b8 == [0, 9095, 10000], "Boundary is not correct in T8"
    validate_chunk_boundary_detection(b8, random_str, ["<E>"], 2)

    random_str2 = "".join(random.choices(string.ascii_letters + string.digits, k=10000))
    # Modify position 9500 to "<E>"
    random_str2 = random_str2[:9500] + "<E>" + random_str2[9503:]
    with open("temp_9.txt", "w") as f:
        f.write(random_str2)
    b9 = chunk_boundary_detection("temp_9.txt", 2, ["<E>"])
    assert len(random_str2) == 10000, "Random string is not 10,000 bytes"
    assert b9 == [0, 9500, 10000], "Boundary is not correct in T9"
    validate_chunk_boundary_detection(b9, random_str2, ["<E>"], 2)
    
    # Remove the temp files
    os.remove("temp_8.txt")
    os.remove("temp_9.txt")

    # T10 - T15: Robustness tests
    input_strs = ["abcdefgh<A>x<B>y", "A牛B<E>狗CDE", "abc", "abc", "abc", "abc"]
    chunk_nums = [2, 3, 8, 0, 2, 2]
    special_tokens: list[list[str]] = [["<B>","<A>"], ["<E>"], ["<E>"], ["<E>"], [], ["<E>",""]]
    expected_boundaries: list[list[int]] = [[0,8,16], [0,5,14], [0,3], None, None, None]

    # Save the input_strs to 6 temp files
    for i, input_str in enumerate(input_strs):
        with open(f"temp_{i + 10}.txt", "w") as f:
            f.write(input_str)

    # T10
    b10 = chunk_boundary_detection("temp_10.txt", chunk_nums[0], special_tokens[0])
    assert b10 == expected_boundaries[0], "Boundary is not correct in T10"
    validate_chunk_boundary_detection(b10, input_strs[0], special_tokens[0], chunk_nums[0])
    # T11
    b11 = chunk_boundary_detection("temp_11.txt", chunk_nums[1], special_tokens[1])
    assert b11 == expected_boundaries[1], "Boundary is not correct in T11"
    validate_chunk_boundary_detection(b11, input_strs[1], special_tokens[1], chunk_nums[1])
    # T12
    b12 = chunk_boundary_detection("temp_12.txt", chunk_nums[2], special_tokens[2])
    assert b12 == expected_boundaries[2], "Boundary is not correct in T12"
    validate_chunk_boundary_detection(b12, input_strs[2], special_tokens[2], chunk_nums[2])

    # T13
    with pytest.raises(AssertionError):
        b13 = chunk_boundary_detection("temp_13.txt", chunk_nums[3], special_tokens[3])
    # T14
    with pytest.raises(AssertionError):
        b14 = chunk_boundary_detection("temp_14.txt", chunk_nums[4], special_tokens[4])
    # T15
    with pytest.raises(AssertionError):
        b15 = chunk_boundary_detection("temp_15.txt", chunk_nums[5], special_tokens[5])
    
    # Remove the temp files
    for i in range(len(input_strs)):
        os.remove(f"temp_{i + 10}.txt")


def build_chunk_frequency_dict(input_path: str, offsets: tuple[int, int], special_tokens: list[str]) -> dict[str, int]:
    frequency_dict: dict[str, int] = {}
    start, end = offsets
    read_bytes = b''
    with open(input_path, "rb") as f:
        f.seek(start)
        read_bytes = f.read(end - start)
    
    read_str = read_bytes.decode("utf-8")
    frequency_dict = init_frequency_dict(read_str, special_tokens)
    
    return frequency_dict

def validate_build_chunk_frequency_dict() -> None:
    # Test cases for 5 test
    input_strs = ["hello world", "hello world", "cat<E>dog", "<E>", "A牛B<E>狗CDE"]
    offsets = [(0,5), (5,11), (3,9), (0,3), (5,14)]
    special_tokens_list = [[], [], ["<E>"], ["<E>"], ["<E>"]]
    expected_output_dicts = [{"hello":1}, {" world":1}, {"dog":1}, {}, {"狗CDE":1}]

    # Save the input_strs to 5 temp files
    for i, input_str in enumerate(input_strs):
        with open(f"temp_{i}.txt", "w") as f:
            f.write(input_str)

    for i in range(len(input_strs)):
        frequency_dict = build_chunk_frequency_dict(f"temp_{i}.txt", offsets[i], special_tokens_list[i])
        assert frequency_dict == expected_output_dicts[i], "Frequency dictionary is not correct in T" + str(i + 1)
    
    # Remove the temp files
    for i in range(len(input_strs)):
        os.remove(f"temp_{i}.txt")

def reduce_frequency_dict(freq_list: list[dict[str, int]]) -> dict[str, int]:
    reduced_freq_dict: dict[str, int] = {}
    if len(freq_list) == 0:
        return reduced_freq_dict
    for freq_dict in freq_list:
        for token, freq in freq_dict.items():
            if token in reduced_freq_dict:
                reduced_freq_dict[token] += freq
            else:
                reduced_freq_dict[token] = freq
    return reduced_freq_dict

def build_freq_dict(input_path: str, special_tokens: list[str], chunk_num: int) -> dict[str, int]:
    freq_dict: dict[str, int] = {}
    boundaries = chunk_boundary_detection(input_path, chunk_num, special_tokens)
    chunk_freq_dict_list = []
    for i in range(len(boundaries) - 1):
        offsets = (boundaries[i], boundaries[i + 1])
        chunk_freq_dict_list.append(build_chunk_frequency_dict(input_path, offsets, special_tokens))
    
    freq_dict = reduce_frequency_dict(chunk_freq_dict_list)
    return freq_dict

def validate_reduce_frequency_dict() -> None:
    # 6 Test cases
    input_dict_lists: list[list[dict[str, int]]] = [
        [],
        [{"cat":2}],
        [{"cat":2},{"cat":3}],
        [{"cat":2},{"dog":3}],
        [{},{"cat":2},{}],
        [{"cat":2," cat":3},{"cat":4," cat":1}]
    ]
    expected_results: list[dict[str, int]] = [
        {},
        {"cat":2},
        {"cat":5},
        {"cat":2,"dog":3},
        {"cat":2},
        {"cat":6," cat":4}
    ]

    for i in range(len(expected_results)):
        reduced_freq_dict = reduce_frequency_dict(input_dict_lists[i])
        assert reduced_freq_dict == expected_results[i], "Reduced frequency dictionary is not correct in T" + str(i + 1)

def validate_equivalent_freq_dicts(input_path: str, special_tokens: list[str]) -> None:
    # Compare the results of init_frequency_dict and build_chunk_frequency_dict
    input_text = open(input_path, "r").read()
    init_freq_dict = init_frequency_dict(input_text, special_tokens)
    partitioned_freq_dict = build_freq_dict(input_path, special_tokens, 4)
    assert init_freq_dict == partitioned_freq_dict, "Frequency dictionary is not correct"

def unit_test_equivalent_freq_dicts() -> None:
    # 5 test cases
    input_strs = [
        "cat cat<E>cat dog",
        "A牛B<E>狗CDE",
        "<E><E><E>",
        ""
    ]
    sp_token_list = [
        ["<E>"],
        ["<E>"],
        ["<E>"],
        ["<E>"],
    ]

    request_chunk_nums = [4, 3, 3, 4]
    expected_freq_dicts = [
        {"cat":2," cat":1," dog":1},
        {"A牛B":1,"狗CDE":1},
        {},
        {}
    ]
    # Build temp files for the input_strs
    for i, input_str in enumerate(input_strs):
        with open(f"temp_{i}.txt", "w") as f:
            f.write(input_str)
    
    for i in range(len(input_strs)):
        freq_dict = build_freq_dict(f"temp_{i}.txt", sp_token_list[i], request_chunk_nums[i])
        assert freq_dict == expected_freq_dicts[i], "Frequency dictionary is not correct in T" + str(i + 1)
    
    # Remove the temp files
    for i in range(len(input_strs)):
        os.remove(f"temp_{i}.txt")


def build_freq_dict_parallel(input_path: str, special_tokens: list[str], chunk_num: int, num_workers: int = os.cpu_count()) -> dict[str, int]:
    assert num_workers > 0, "Number of workers must be greater than 0"
    assert os.path.exists(input_path), "Input path does not exist"

    file_size = os.path.getsize(input_path)
    if file_size == 0:
        return {}

    if num_workers == 1:
        return build_freq_dict(input_path, special_tokens, chunk_num)

    freq_dict: dict[str, int] = {}
    chunk_freq_dict_list = []
    boundaries = chunk_boundary_detection(input_path, chunk_num, special_tokens)

    # prepare offsets list
    offsets_list = []
    for i in range(len(boundaries) - 1):
        offsets_list.append((boundaries[i], boundaries[i + 1]))

    # Use multiprocessing to build the frequency dictionary
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = [ex.submit(build_chunk_frequency_dict, input_path, offsets_list[i], special_tokens) for i in range(len(offsets_list))]
        for fut in as_completed(futures):
            # Merge the frequency dictionary
            # Handle exception from the future
            try:
                chunk_freq_dict_list.append(fut.result())
            except Exception as e:
                print(f"Error building frequency dictionary: {e}")
    
    freq_dict = reduce_frequency_dict(chunk_freq_dict_list)
    return freq_dict  

def validate_build_freq_dict_parallel() -> None:
    input_strs = [
        "hello world",
        "cat<E>cat<E>dog",
        "cat<E>cat<E>cat<E>cat",
        "abc<E>def<E>ghi",
        "hello world hello world",
        "",
        "<E><E><E>",
        "A牛B<E>狗🐮",
        "cat<A> dog<B>cat",
        "cat cat<E>cat cat<E>cat cat"
    ]
    sp_tokens = [
        ["<E>"],
        ["<E>"],
        ["<E>"],
        ["<E>"],
        ["<E>"],
        ["<E>"],    
        ["<E>"],
        ["<E>"],
        ["<B>","<A>"],
        ["<E>"]
    ]
    chunk_nums = [1,3,7,5,8,8,3,3,6,6]
    num_workers = [1,1,2,8,4,4,3,2,3,4]

    expected_results = [
        {"hello":1," world":1},
        {"cat":2,"dog":1},
        {"cat":4},
        {"abc":1,"def":1,"ghi":1},
        {"hello":1," world":2," hello":1},
        {},
        {},
        {"A牛B":1,"狗":1,"🐮":1},
        {"cat":2," dog":1},
        {"cat":3," cat":3}
    ]

    # Save the input_strs to 10 temp files
    for i, input_str in enumerate(input_strs):
        with open(f"temp_{i}.txt", "w") as f:
            f.write(input_str)

    for i in range(len(input_strs)):
        freq_dict = build_freq_dict_parallel(f"temp_{i}.txt", sp_tokens[i], chunk_nums[i], num_workers[i])
        assert freq_dict == expected_results[i], "[Parallel] Frequency dictionary is not correct in T" + str(i + 1)
    
    # Remove the temp files
    for i in range(len(input_strs)):
        os.remove(f"temp_{i}.txt")

# Test init_vocab
if __name__ == '__main__':
    validate_init_vocab()
    validate_init_frequency_dict()
    unit_test_chunk_boundary_detection()
    validate_build_chunk_frequency_dict()
    validate_reduce_frequency_dict()
    random_str = "".join(random.choices(string.ascii_letters + string.digits, k=10000))
    with open("input.txt", "w") as f:
        f.write(random_str)
    validate_equivalent_freq_dicts("input.txt", ["<E>"])
    os.remove("input.txt")

    validate_build_freq_dict_parallel()