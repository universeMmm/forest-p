"""Permission-scoped, one-reader notifications for a proven same-host worker pair."""
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import struct
import sys
import tempfile
import time


_CHUNK = 64 * 1024
_LIMIT = 1024 * 1024
_LAST = 1 << 31
_EXTERNAL = (1 << 32) - 1


def available():
    return (os.name == "posix" and hasattr(socket, "AF_UNIX") and hasattr(os, "geteuid")
            and (hasattr(socket, "SO_PEERCRED") or hasattr(socket.socket, "getpeereid")
                 or sys.platform in ("darwin", "freebsd", "openbsd", "netbsd")))


def _peer_uid(sock):
    if hasattr(sock, "getpeereid"):
        return sock.getpeereid()[0]
    if sys.platform.startswith("linux") and hasattr(socket, "SO_PEERCRED"):
        return struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]
    uid, gid = ctypes.c_uint(), ctypes.c_uint()
    fn = ctypes.CDLL(None, use_errno=True).getpeereid
    fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
    fn.restype = ctypes.c_int
    if fn(sock.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return uid.value


def _root():
    root = Path("/tmp").resolve(strict=True)
    info = root.stat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid not in (0, os.geteuid()) or
            info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX):
        raise PermissionError("Untrusted local temporary root")
    return root


def _identity(directory):
    folder, entry = directory.lstat(), (directory / "s").lstat()
    uid = os.geteuid()
    if (not stat.S_ISDIR(folder.st_mode) or stat.S_IMODE(folder.st_mode) != 0o700 or folder.st_uid != uid
            or not stat.S_ISSOCK(entry.st_mode) or stat.S_IMODE(entry.st_mode) != 0o600
            or entry.st_uid != uid or entry.st_nlink != 1):
        raise PermissionError("Unsafe host notification endpoint")
    return [folder.st_dev, folder.st_ino, entry.st_dev, entry.st_ino]


def _reap(directory, identity):
    """Retry just our two named entries when the filesystem permits cleanup again."""
    try:
        folder = directory.lstat()
        if (folder.st_dev, folder.st_ino) == identity:
            (directory / "s").unlink(missing_ok=True)
            directory.rmdir()
    except OSError:
        pass


def _remaining(sock, deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Host notification deadline expired")
    sock.settimeout(left)


def _read(sock, size, deadline):
    out = bytearray(size)
    view = memoryview(out)
    while view:
        _remaining(sock, deadline)
        amount = sock.recv_into(view)
        if not amount:
            raise EOFError("Host notification peer disconnected")
        view = view[amount:]
    return bytes(out)


def _write(sock, payload, deadline):
    _remaining(sock, deadline)
    sock.sendall(payload)


class Channel:
    def __init__(self, sock, timeout, store=None):
        self.sock = sock
        self.timeout = timeout.total_seconds() if hasattr(timeout, "total_seconds") else float(timeout)
        self.store = store
        self.received = None
        self.spill = None
        self._verified = False

    def describe(self):
        if not self._verified:
            return dict(backend="AF_UNIX/SOCK_STREAM", mutual_proof=False)
        return dict(backend="AF_UNIX/SOCK_STREAM", directory_mode=0o700, socket_mode=0o600,
                    same_uid=True, mutual_proof=True, listener_unlinked=True)

    def _poison(self):
        if self.sock is not None:
            sock, self.sock = self.sock, None
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            finally:
                sock.close()

    def close(self):
        self._poison()
        self.received = None
        if self.spill is not None:
            key, self.spill = self.spill, None
            try:
                self.store.delete_key(key)
            except Exception:
                pass  # A failed global Store can also retain original public collective keys.

    def acknowledged(self):
        # The only reader has already retired any spilled header before its global ACK.
        self.spill = None

    def set(self, key, value):
        if self.sock is None:
            raise ConnectionError("Closed host notification channel")
        value = value.encode() if isinstance(value, str) else value
        tag = sha256(key.encode()).digest()
        deadline = time.monotonic() + self.timeout
        if self.spill != key:
            self.spill = None  # A later step implies the reader already ACKed and retired the last.
        try:
            if len(value) > _LIMIT:
                if self.store is None:
                    raise ValueError("No Store for oversized host notification")
                self.spill = key
                self.store.set(key, value)
                _write(self.sock, tag + struct.pack("!I", _EXTERNAL), deadline)
                return
            for pos in range(0, max(1, len(value)), _CHUNK):
                part = value[pos:pos + _CHUNK]
                n = len(part) | (_LAST if pos + len(part) == len(value) else 0)
                _write(self.sock, tag + struct.pack("!I", n) + part, deadline)
                tag = b""
        except Exception:
            self._poison()
            raise

    def get(self, key):
        if self.sock is None:
            raise ConnectionError("Closed host notification channel")
        deadline = time.monotonic() + self.timeout
        try:
            if self.received is not None:
                raise ValueError("Previous host notification was not retired")
            head = _read(self.sock, 36, deadline)
            if head[:32] != sha256(key.encode()).digest():
                raise ValueError("Unexpected host notification key")
            size, = struct.unpack("!I", head[32:])
            if size == _EXTERNAL:
                if self.store is None:
                    raise ValueError("No Store for external host notification")
                data = self.store.get(key)
                self.received = (key, True)
                return data
            data = bytearray()
            while True:
                n = size & ~_LAST
                if n > _CHUNK or (not n and not size & _LAST) or len(data) + n > _LIMIT:
                    raise ValueError("Invalid host notification length")
                data.extend(_read(self.sock, n, deadline))
                if size & _LAST:
                    self.received = (key, False)
                    return bytes(data)
                size, = struct.unpack("!I", _read(self.sock, 4, deadline))
        except Exception:
            self._poison()
            raise

    def delete_key(self, key):
        if self.received is None or self.received[0] != key:
            return False
        _, external = self.received
        self.received = None
        return self.store.delete_key(key) if external else True


def _server(temp, listener):
    directory = Path(temp.name)
    path = directory / "s"
    listener.bind(str(path))
    path.chmod(0o600)
    ids = _identity(directory)
    listener.listen(1)
    secret = secrets.token_bytes(32)
    return [directory.name, ids, secret.hex()], secret


def _client(offer, sock, deadline):
    name, ids, challenge = offer
    if not isinstance(name, str) or not re.fullmatch(r"fp-[a-z0-9_]{8}", name):
        raise ValueError("Invalid host notification directory")
    directory = _root() / name
    if _identity(directory) != ids:
        raise ValueError("Host endpoint identity mismatch")
    challenge = bytes.fromhex(challenge)
    if len(challenge) != 32:
        raise ValueError("Invalid host notification challenge")
    _remaining(sock, deadline)
    sock.connect(str(directory / "s"))
    if _peer_uid(sock) != os.geteuid():
        raise PermissionError("Different host notification peer UID")
    nonce = secrets.token_bytes(32)
    _write(sock, challenge + nonce, deadline)
    return sha256(nonce).hexdigest(), sha256(b"server" + challenge + nonce).digest()


def _discard_votes(store, keys):
    remaining = []
    for key in keys:
        try:
            store.delete_key(key)
        except Exception:
            remaining.append(key)
    return remaining


def connect(store, prefix, rank, leader, *, resources=None):
    """Agree a verified private stream or retain the original pair route."""
    timeout = store.timeout
    probe = min(2., timeout.total_seconds() / 4)
    base = f"{prefix}/host-unix-v1/{leader}/"
    offer, vote, ready, commit = [base + part for part in ("offer", "vote", "ready", "commit")]
    sock = listener = temp = None
    directory = identity = None
    try:
        if rank == leader:
            descriptor = None
            try:
                temp = tempfile.TemporaryDirectory(prefix="fp-", dir=_root())
                directory = Path(temp.name)
                folder = directory.lstat()
                identity = folder.st_dev, folder.st_ino
                listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                descriptor, challenge = _server(temp, listener)
            except Exception:
                pass
            store.set(offer, json.dumps(descriptor))
            response = store.get(vote)
            proved = False
            try:
                if descriptor is not None and response != b"0":
                    deadline = time.monotonic() + probe
                    _remaining(listener, deadline)
                    sock, _ = listener.accept()
                    if _peer_uid(sock) != os.geteuid():
                        raise PermissionError("Different host notification peer UID")
                    data = _read(sock, 64, deadline)
                    if data[:32] != challenge or sha256(data[32:]).hexdigest().encode() != response:
                        raise ValueError("Host notification proof mismatch")
                    _write(sock, sha256(b"server" + data).digest(), deadline)
                    proved = True
                if listener is not None:
                    listener.close()
                    listener = None
                if temp is not None:
                    temp.cleanup()
                    if os.path.lexists(temp.name):
                        raise OSError("Host notification directory still exists")
                    temp = None
            except Exception:
                proved = False
            store.set(ready, b"1" if proved else b"0")
            committed = store.get(commit) == b"1" and proved
            # Both workers consumed the decision. Key retirement cannot revoke it on one side.
            pending = _discard_votes(store, (offer, vote, ready, commit))
            if pending:
                if resources is not None:
                    resources.callback(_discard_votes, store, pending)
                else:
                    _discard_votes(store, pending)
        else:
            raw = store.get(offer)
            response = b"0"
            try:
                descriptor = json.loads(raw)
                if descriptor is not None:
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    response, expected = _client(descriptor, sock, time.monotonic() + probe)
            except Exception:
                response = b"0"
            store.set(vote, response)
            delivered = store.get(ready) == b"1"
            committed = False
            if delivered and response != b"0":
                try:
                    committed = (_read(sock, 32, time.monotonic() + probe) == expected and
                                 not os.path.lexists(_root() / descriptor[0]))
                except Exception:
                    pass
            store.set(commit, b"1" if committed else b"0")
        if committed:
            channel = Channel(sock, timeout, store)
            channel._verified = True
            sock = None
            return channel
        return None
    finally:
        if sock is not None:
            sock.close()
        if listener is not None:
            listener.close()
        if temp is not None:
            try:
                temp.cleanup()
            except Exception:
                if directory is not None and identity is not None:
                    _reap(directory, identity)
                    if resources is not None and os.path.lexists(directory):
                        resources.callback(_reap, directory, identity)
