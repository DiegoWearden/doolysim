import pytest

from doolysim.network.message_size import (collective_type, derive_message_bytes,
                                           dtype_bytes)


def test_tokens_scaled_by_dim_and_dtype():
    # Llama-3.1-8B hidden=4096, bf16, 2048 tokens
    assert derive_message_bytes("NUM_TOKS", 4096, "bfloat16",
                                num_tokens=2048, num_requests=3) == 2048 * 4096 * 2


def test_requests_use_request_count():
    assert derive_message_bytes("NUM_REQS", 128256, "torch.float32",
                                num_tokens=2048, num_requests=3) == 3 * 128256 * 4


def test_dtype_names():
    assert dtype_bytes("torch.float16") == dtype_bytes("float16") == 2
    assert dtype_bytes("float8_e4m3fn") == 1
    with pytest.raises(ValueError):
        dtype_bytes("complex64")


def test_bad_inputs():
    with pytest.raises(ValueError):
        derive_message_bytes("BATCH", 4096, "bfloat16", num_tokens=1, num_requests=1)
    with pytest.raises(ValueError):
        derive_message_bytes("NUM_TOKS", 0, "bfloat16", num_tokens=1, num_requests=1)


def test_collective_type():
    assert collective_type("all_reduce") == "all_reduce"
    assert collective_type("reduce_scatterv_into_output") == "reduce_scatter"
    with pytest.raises(ValueError):
        collective_type("send")
