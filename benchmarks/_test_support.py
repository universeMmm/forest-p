"""PyTorch prerequisites and local Store fixtures for training tests."""

from datetime import timedelta
import os
from threading import Condition
import unittest

from forest_p._optional import optional_torch


torch, reason = optional_torch()


class _ThreadStore:
    """In-process byte Store for PyTorch builds that omit HashStore."""

    def __init__(self, timeout):
        self.timeout = timeout
        self.values = {}
        self.condition = Condition()

    def set(self, key, value):
        with self.condition:
            self.values[key] = value.encode() if isinstance(value, str) else bytes(value)
            self.condition.notify_all()

    def multi_get(self, keys):
        with self.condition:
            if not self.condition.wait_for(lambda: all(k in self.values for k in keys), self.timeout):
                raise TimeoutError(f"Missing Store keys: {[k for k in keys if k not in self.values]}")
            return [self.values[k] for k in keys]

    def get(self, key):
        return self.multi_get([key])[0]

    def add(self, key, value):
        with self.condition:
            result = int(self.values.get(key, b"0")) + value
            self.values[key] = str(result).encode()
            self.condition.notify_all()
            return result

    def check(self, keys):
        with self.condition:
            return all(key in self.values for key in keys)

    def wait(self, keys):
        self.multi_get(keys)

    def delete_key(self, key):
        with self.condition:
            return self.values.pop(key, None) is not None

    def num_keys(self):
        with self.condition:
            return len(self.values)


def local_test_store(timeout=15):
    store_type = getattr(torch.distributed, "HashStore", None)
    if store_type is None:
        return _ThreadStore(timeout)
    store = store_type()
    store.set_timeout(timedelta(seconds=timeout))
    return store


def setUpModule():
    """unittest setUpModule hook shared by training-only test modules."""
    if torch is not None:
        return
    if any(os.environ.get(flag) == "1" for flag in ("FOREST_P_REQUIRE_CUDA", "FOREST_P_REQUIRE_MPS")):
        raise RuntimeError(f"GPU training was required but PyTorch is unavailable: {reason}")
    raise unittest.SkipTest(reason)
