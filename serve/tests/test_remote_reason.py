"""What makes a request provably local: the socket peer, the headers it carries and the reasons it can be refused.

    python -m pytest serve/tests/test_remote_reason.py -q
"""
from __future__ import annotations

import email.message
import unittest

from serve.security import loopback_peer, peer_of, remote_reason


def headers(**pairs) -> email.message.Message:
    m = email.message.Message()
    for k, v in pairs.items():
        m[k] = v
    return m


class Peer(unittest.TestCase):
    def test_the_peer_of_a_socket_address(self):
        self.assertEqual(peer_of(("1.2.3.4", 5)), "1.2.3.4")
        self.assertEqual(peer_of(("127.0.0.1", 5)), "127.0.0.1")
        self.assertEqual(peer_of(("::1", 5)), "::1")
        self.assertEqual(peer_of(("::ffff:127.0.0.1", 5)), "::ffff:127.0.0.1")

    def test_what_counts_as_loopback(self):
        self.assertTrue(loopback_peer("127.0.0.1"))
        self.assertTrue(loopback_peer("::1"))
        self.assertTrue(loopback_peer("::ffff:127.0.0.1"))          # an IPv4-mapped loopback
        self.assertFalse(loopback_peer("::ffff:192.168.1.5"))       # a mapped LAN address does not
        self.assertFalse(loopback_peer("192.168.1.5"))


class Local(unittest.TestCase):
    def test_a_clean_request_from_this_machine(self):
        self.assertEqual(remote_reason(("127.0.0.1", 5), headers(Host="localhost:8080")), "")

    def test_a_peer_from_another_machine(self):
        self.assertEqual(remote_reason(("192.168.1.5", 5), None), "peer")
        self.assertEqual(remote_reason(("::ffff:192.168.1.5", 5), None), "peer")

    def test_no_peer_at_all(self):
        self.assertEqual(remote_reason((), None), "no-peer")

    def test_headers_without_a_local_peer_never_count_as_local(self):
        self.assertEqual(remote_reason(("1.2.3.4", 5), headers(Host="localhost")), "peer")

    def test_a_proxy_header_makes_it_remote(self):
        self.assertEqual(remote_reason(("127.0.0.1", 5),
                                       headers(Host="localhost", **{"X-Forwarded-For": "1.2.3.4"})), "forwarded")
        self.assertEqual(remote_reason(("127.0.0.1", 5),
                                       headers(Host="localhost", **{"X-Real-Ip": "x"})), "forwarded")

    def test_a_host_that_is_not_ours_makes_it_remote(self):
        self.assertEqual(remote_reason(("127.0.0.1", 5), headers(Host="evil.example.com")), "host")

    def test_an_origin_or_a_fetch_metadata_other_than_none_makes_it_remote(self):
        self.assertEqual(remote_reason(("127.0.0.1", 5),
                                       headers(Host="localhost", Origin="https://x.com")), "origin")
        self.assertEqual(remote_reason(("127.0.0.1", 5),
                                       headers(Host="localhost", **{"Sec-Fetch-Site": "cross-site"})), "origin")
        self.assertEqual(remote_reason(("127.0.0.1", 5),
                                       headers(Host="localhost", **{"Sec-Fetch-Site": "none"})), "")
        self.assertEqual(remote_reason(("127.0.0.1", 5),
                                       headers(Host="localhost", **{"Sec-Fetch-Site": "same-origin"})), "origin")

    def test_headers_none_is_remote(self):
        self.assertEqual(remote_reason(("127.0.0.1", 5), None), "headers")
