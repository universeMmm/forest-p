"""The physical Qwen preflight never attempts to connect or resolve a name."""

import unittest
from unittest.mock import patch

from benchmarks.qwen_endpoint import validate_address


class PhysicalAddressTests(unittest.TestCase):
    def test_ip_literals_and_interface_zones(self):
        for value in ("10.10.1.2", "192.0.2.22", "2001:db8::ab", "fe80::12%en0",
                      "fe80::1%12", "fe80::1%eth0.123", "fe80::42%veth_0-2",
                      "::ffff:192.0.2.1", "2001:db8:1:2:3:4:5:6"):
            with self.subTest(value=value):
                self.assertIsNone(validate_address(value))

    def test_hostnames_do_not_trigger_dns_or_socket_creation(self):
        with patch("socket.getaddrinfo", side_effect=AssertionError), \
                patch("socket.gethostbyname", side_effect=AssertionError), \
                patch("socket.socket", side_effect=AssertionError):
            for value in ("gpu", "M5-Mac", "node1.example.org.", "3d-workstation.local", "10.gpu",
                          "工作站.local", "a" * 63, ".".join(["x" * 63] * 3 + ["y" * 61]) + "."):
                with self.subTest(value=value):
                    self.assertIsNone(validate_address(value))

    def test_local_and_wildcard_literals_cannot_be_used_as_the_master(self):
        for value in ("localhost", "LOCALHOST.", "worker.localhost", "0.0.0.0", "127.0.0.1",
                      "127.55.66.77", "::", "::1", "0:0:0:0:0:0:0:1", "::1%lo0",
                      "::ffff:127.0.0.1", "::ffff:7f00:2%3", "::ffff:0.0.0.0", "::ffff:0:0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_address(value)

    def test_ambiguous_numeric_forms(self):
        for value in ("127.1", "127.0.0.1.", "127.00.0.1", "0", "0x7F000001", "0x7f.0.0.1",
                      "0177.1", "2130706433", "10.0.1", "192.168.1.256", "0.0.0.0."):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_address(value)

    def test_rejects_url_port_brackets_broken_zone_and_malformed_names(self):
        for value in ("", " ", None, 1, "my host", "name\n", "server\x00", "192.0.2.1:29501",
                      "node:29501", "http://10.0.0.11", "user@host", "[::1]", "[2001:db8::1]:2345",
                      "192.0.2.1%3", "lab%1", "fe80::1%", "fe80::1%en0%1", "fe80::1%en0:1234",
                      "fe80::1%.", "fe80::1%..", "fe80::1%eth0/64", "node..local",
                      ".abc", "bad-", "-bad", "a" * 64,
                      ".".join(["x" * 63] * 3 + ["y" * 62]), "\ud800"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_address(value)

    def test_error_text_does_not_echo_the_input(self):
        for value in ("hidden-name.invalid:123", "http://user:password@x", "private.localhost",
                      "fe80::1%secret/path", "a" * 64):
            with self.subTest(value=value), self.assertRaises(ValueError) as caught:
                validate_address(value)
            self.assertNotIn(value, str(caught.exception))
