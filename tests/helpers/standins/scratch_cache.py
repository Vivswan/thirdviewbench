"""A stand-in run by tests/test_scratch.py as its own pytest process: it reads where tiktoken's cache was pointed.

The control names the expected value in EXPECTED_TIKTOKEN_CACHE_DIR, or leaves it unset where the
conftest must leave TIKTOKEN_CACHE_DIR unset, as when DATA_GYM_CACHE_DIR already says where.
"""

import os


def test_the_cache_dir_is_as_the_control_expects() -> None:
    assert os.environ.get("TIKTOKEN_CACHE_DIR") == os.environ.get(
        "EXPECTED_TIKTOKEN_CACHE_DIR"
    )
