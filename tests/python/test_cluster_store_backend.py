import errno
import os
import socket
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock, patch

from forest_p import cluster


class ManagedServerTests(unittest.TestCase):
    def test_launch_never_uses_a_client_or_external_store_backend_flag(self):
        class TCPStore:
            port = 3000
            libuvBackend = True

        endpoint = cluster._Endpoint('tcp', 'localhost', 3000)
        for store, rank, num_nodes, expected in [(None, 0, 2, True), (None, 1, 2, False),
                                                (object(), 0, 2, None), (None, 0, 1, None)]:
            with self.subTest(rank=rank, num_nodes=num_nodes, external=store is not None):
                connection = TCPStore()
                torch = Mock(distributed=Mock(TCPStore=TCPStore))
                with (patch.object(cluster, 'require_torch', return_value=torch), patch.object(cluster.os, 'name', 'posix'),
                      patch.object(cluster, '_open_store', return_value=(connection, endpoint)),
                      patch.object(cluster, 'register_cluster', side_effect=StopIteration) as register):
                    with self.assertRaises(StopIteration):
                        cluster.launch(lambda ctx: None, node_rank=rank, num_nodes=num_nodes, prefix='case', store=store)
                self.assertIs(register.call_args.kwargs['_managed_libuv'], expected)

    def test_success_uses_one_bound_handle_and_releases_python_ownership(self):
        listener = Mock()
        listener.fileno.return_value = listener.detach.return_value = 31
        provider = Mock()
        result = cluster._managed_server(provider, listener, 'localhost', 3000, timedelta(seconds=2), True)
        self.assertIs(result, provider.TCPStore.return_value)
        provider.TCPStore.assert_called_once_with('localhost', 3000, None, True, timedelta(seconds=2),
                                                  wait_for_workers=False, use_libuv=True, master_listen_fd=31)
        listener.detach.assert_called_once_with()

    def test_only_pre_adoption_rejections_reuse_the_bound_handle_and_deadline(self):
        messages = (
            'use_libuv was requested but PyTorch was build without libuv support',
            'The libuv TCPStore backend does not support initialization with an listen fd. '
            'Please switch to the legacy TCPStore by setting environment variable USE_LIBUV to "0".',
            'use_libuv was requested but PyTorch was built without libuv support, run with USE_LIBUV=0 to disable it.',
        )
        for message in messages:
            with self.subTest(message=message):
                listener = Mock()
                listener.fileno.return_value = listener.detach.return_value = 41
                provider = Mock()
                server = object()
                provider.TCPStore.side_effect = [RuntimeError(message), server]
                with patch.object(cluster.time, 'monotonic', side_effect=[10., 11.25]):
                    result = cluster._managed_server(provider, listener, 'localhost', 3000, timedelta(seconds=2), True)
                self.assertIs(result, server)
                first, second = provider.TCPStore.call_args_list
                self.assertEqual(first.args[:4], second.args[:4])
                self.assertEqual([first.args[-1], second.args[-1]], [timedelta(seconds=2), timedelta(seconds=.75)])
                self.assertEqual([call.kwargs['master_listen_fd'] for call in (first, second)], [41, 41])
                self.assertEqual([call.kwargs['use_libuv'] for call in (first, second)], [True, False])
                listener.detach.assert_called_once_with()

    def test_ambiguous_failure_is_terminal_and_expired_fallback_keeps_python_ownership(self):
        provider = Mock()
        listener = Mock()
        error = RuntimeError('listen failed after adopting socket')
        provider.TCPStore.side_effect = error
        with self.assertRaises(RuntimeError) as caught:
            cluster._managed_server(provider, listener, 'localhost', 3000, timedelta(seconds=2), True)
        self.assertIs(caught.exception, error)
        self.assertEqual(provider.TCPStore.call_count, 1)
        listener.detach.assert_called_once_with()
        listener.close.assert_not_called()
        provider.reset_mock()
        listener.reset_mock()
        provider.TCPStore.side_effect = RuntimeError('use_libuv was requested but PyTorch was build without libuv support')
        with patch.object(cluster.time, 'monotonic', side_effect=[10., 12.]), self.assertRaises(TimeoutError):
            cluster._managed_server(provider, listener, 'localhost', 3000, timedelta(seconds=2), True)
        self.assertEqual(provider.TCPStore.call_count, 1)
        listener.detach.assert_not_called()  # The enclosing socket context will close the unadopted handle.


class OwnerProvenanceTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch.distributed as dist
        except ImportError:
            self.skipTest('requires PyTorch Store')
        if not dist.is_available():
            self.skipTest('requires distributed Store')
        self.dist = dist

    def test_committed_root_offer_and_every_managed_node_are_required(self):
        for hints, expected in [([True, False], True), ([False, False], False), ([True, None], False),
                                ([None, True], False), ([None, None], False)]:
            with self.subTest(hints=hints):
                store = self.dist.HashStore()
                store.set_timeout(timedelta(seconds=2))
                def enroll(rank):
                    return cluster.register_cluster(store, prefix='run', num_nodes=2, node_rank=rank,
                                                    devices=['cpu'], host=f'node{rank}', _managed_libuv=hints[rank])
                with ThreadPoolExecutor(max_workers=2) as pool:
                    # Register the non-owner first as well; the admission coordinator can be any node.
                    memberships = list(pool.map(enroll, (1, 0)))
                self.assertEqual([m._native_libuv for m in memberships], [expected, expected])
                context = cluster.ClusterContext(memberships[0].local_ranks[0], memberships[0], 'cpu', store)
                with patch.object(cluster, 'HybridTrainer') as trainer:
                    context.trainer(object())
                self.assertIs(trainer.call_args.kwargs['_native_libuv'], expected)

    def test_moved_listener_admission_uses_its_proof_and_rejects_disagreement(self):
        cases = (([1, 1], [False, True], True), ([1, 1], [True, False], False),
                 ([0, 1], [True, True], None), ([1, 1], [None, True], None))
        for owners, hints, expected in cases:
            with self.subTest(owners=owners, hints=hints):
                store = self.dist.HashStore()
                store.set_timeout(timedelta(seconds=2))

                def enroll(rank):
                    args = dict(prefix='moved', num_nodes=2, node_rank=rank, devices=['cpu'],
                                host=f'node{rank}', _managed_libuv=hints[rank], _managed_store_node=owners[rank])
                    if expected is None:
                        with self.assertRaisesRegex(ValueError, 'disagree on the managed Store node'):
                            cluster.register_cluster(store, **args)
                        return None
                    membership = cluster.register_cluster(store, **args)
                    self.assertEqual([member.node_rank for member in membership.ranks], [0, 1])
                    return membership._native_libuv

                with ThreadPoolExecutor(max_workers=2) as pool:
                    self.assertEqual(list(pool.map(enroll, (0, 1))), [expected, expected])

    @unittest.skipUnless(os.name == 'posix', 'managed libuv selection requires POSIX')
    def test_native_owner_round_trip_and_rebind(self):
        timeout = timedelta(seconds=3)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind(('127.0.0.1', 0))
            except OSError as exc:
                if exc.errno in (errno.EPERM, errno.EACCES):
                    self.skipTest('local TCP binding is unavailable')
                raise
            address, port = listener.getsockname()
            server = cluster._managed_server(self.dist, listener, address, port, timeout, True)
        self.assertEqual(server.port, port)
        endpoint = cluster._Endpoint('tcp', address, port)
        peer = endpoint.connect(self.dist, timeout)
        peer.set('client', b'proof')
        self.assertEqual(server.get('client'), b'proof')
        self.assertTrue(server.delete_key('client'))
        self.assertFalse(peer.check(['client']))
        if getattr(server, 'libuvBackend', False):
            self.assertIs(peer.libuvBackend, False)
        del peer, server
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reopened:
            reopened.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            reopened.bind((address, port))
