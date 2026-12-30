"""Close only this study's loopback connection after an atomic checkpoint."""
from contextlib import contextmanager
from select import select
import socket
import socketserver
import subprocess
from threading import Lock, Thread


class _Connection(socketserver.BaseRequestHandler):
    def handle(self):
        peer = self.request
        with socket.create_connection(("127.0.0.1", self.server.destination), timeout=8) as local:
            local.settimeout(None)
            with self.server.lock:
                if self.server.cut:
                    return
                self.server.active.add((peer, local))
            try:
                while True:
                    ready, _, _ = select([peer, local], [], [])
                    for source in ready:
                        data = source.recv(131072)
                        if not data:
                            return
                        (local if source is peer else peer).sendall(data)
            except OSError:
                if not self.server.cut:
                    raise
            finally:
                with self.server.lock:
                    self.server.active.discard((peer, local))


class TestLink(socketserver.ThreadingTCPServer):
    """A disposable, local-only link for one test's own TCPStore."""

    def __init__(self, destination):
        self.destination = destination
        self.lock = Lock()
        self.active = set()
        self.cut = False
        super().__init__(("127.0.0.1", 0), _Connection)

    def disconnect(self):
        with self.lock:
            self.cut = True
            closed = 0
            for pair in self.active:
                for stream in pair:
                    try:
                        stream.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    else:
                        closed += 1
            return closed

    @contextmanager
    def running(self):
        thread = Thread(target=self.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield self
        finally:
            self.disconnect()
            self.shutdown()
            thread.join()


@contextmanager
def fault_link(args):
    # Both workers use the usual loopback port. Only M4's end of this
    # experiment is forwarded via a dedicated local socket on M5.
    with TestLink(args.port) as link, link.running():
        rule = f"127.0.0.1:{args.port}:127.0.0.1:{link.server_address[1]}"
        def control(action):
            subprocess.run([*args.ssh, "-O", action, "-R", rule, args.host], check=True, timeout=10)
        control("forward")
        try:
            yield link
        finally:
            control("cancel")
