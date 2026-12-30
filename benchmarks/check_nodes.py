"""Check registered SSH nodes without prompting, modifying credentials or running training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1] / ".training" / "nodes"
_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _hostname(name):
    return name.strip().rstrip(".").casefold()


def _probe(config, alias, expected, socket=None):
    # Existing masters are useful only if they still reach the registered
    # machine. Do not silently reconnect when a control socket goes stale.
    command = ["ssh", "-n", "-T", "-F", str(config), "-o", "BatchMode=yes",
               "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
               "-o", "ControlMaster=no", "-o", "ClearAllForwardings=yes",
               "-o", "ForwardAgent=no", "-o", "ForwardX11=no", "-o", "PermitLocalCommand=no",
               "-o", "ConnectionAttempts=1", "-o", "ConnectTimeout=4"]
    if socket is None:
        command += ["-o", "ControlPath=none"]
    else:
        command += ["-S", str(socket), "-o", "ProxyCommand=false"]
    try:
        result = subprocess.run([*command, alias, "hostname"], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=8, text=True, errors="replace",
                                env=dict(os.environ, LC_ALL="C"))
    except subprocess.TimeoutExpired:
        return "timeout"
    except OSError:
        return "check_error"
    if result.returncode == 0:
        return "ready" if _hostname(result.stdout) == _hostname(expected) else "identity_mismatch"
    msg = result.stderr.lower()
    for status, clues in (
        ("host_key_failed", ("host key verification failed", "remote host identification has changed",
                             "host key is known for", "host key revoked")),
        ("login_required", ("permission denied (", "authentication failed", "too many authentication failures")),
        ("timeout", ("timed out", "operation timeout")),
        ("unreachable", ("connection refused", "no route to host", "network is unreachable",
                         "could not resolve hostname", "host is down")),
    ):
        if any(clue in msg for clue in clues):
            return status
    return "check_error"


def _check_node(path):
    row = dict(node=path.parent.name, status="invalid_config", via=None)
    try:
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return row
        record = json.loads(path.read_text(encoding="utf-8"))
        config, alias, expected = (record[k] for k in ("ssh_config", "name", "hostname"))
        if not (_ALIAS.fullmatch(config) and _ALIAS.fullmatch(alias)
                and isinstance(expected, str) and _hostname(expected) and len(expected.splitlines()) == 1):
            return row
        config = path.parent / config
        if config.is_symlink() or not config.is_file():
            return row
        if "control_socket" in record:
            name = record["control_socket"]
            if not (_ALIAS.fullmatch(name) and name.endswith(".sock")):
                return row
            socket = path.parent.parent / name
            if not socket.is_symlink() and socket.is_socket():
                status = _probe(config, alias, expected, socket)
                if status in ("ready", "identity_mismatch", "host_key_failed"):
                    return dict(row, status=status, via="session" if status == "ready" else None)
        status = _probe(config, alias, expected)
        return dict(row, status=status, via="batch" if status == "ready" else None)
    except (OSError, TypeError, ValueError, KeyError):
        return row


def check(root=ROOT):
    """Use only the trusted project's private, explicitly registered SSH targets."""
    if not root.exists():
        return []
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected a private node directory")
    paths = sorted(d / "node.json" for d in root.iterdir()
                   if d.is_dir() and not d.is_symlink() and os.path.lexists(d / "node.json"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(_check_node, paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--require-all", action="store_true", help="Fail if no nodes or any login is unavailable")
    args = parser.parse_args()
    nodes = check()
    ready = sum(node["status"] == "ready" for node in nodes)
    print(json.dumps(dict(registered=len(nodes), ready=ready, nodes=nodes), ensure_ascii=False, indent=2))
    return 1 if args.require_all and (not nodes or ready != len(nodes)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
