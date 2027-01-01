"""The Anthropic error shapes and the /v1/audio/speech request rules and WAV framing.

    python -m pytest serve/tests/test_anthropic_errors_and_audio.py -q
"""
from __future__ import annotations

import math
import struct
import unittest

from serve.api.anthropic import ERROR_TYPES, anthropic_error
from serve.api.audio import pcm16_from_floats, parse_speech_request, wav_header


class AnthropicError(unittest.TestCase):
    def test_the_statuses_the_document_maps(self):
        for status, kind in [(401, "authentication_error"), (403, "permission_error"), (404, "not_found_error"),
                             (413, "request_too_large"), (429, "rate_limit_error"), (504, "timeout_error")]:
            self.assertEqual(anthropic_error(status, "m")["error"]["type"], kind)
            self.assertEqual(ERROR_TYPES[status], kind)

    def test_what_the_document_does_not_name(self):
        self.assertEqual(anthropic_error(418, "m")["error"]["type"], "invalid_request_error")
        self.assertEqual(anthropic_error(503, "m")["error"]["type"], "api_error")

    def test_the_shape(self):
        self.assertEqual(anthropic_error(429, "slow"),
                         {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}})


def refused(body: dict) -> str | None:
    try:
        parse_speech_request(body)
        return None
    except ValueError as exc:
        return str(exc)


class SpeechRequest(unittest.TestCase):
    def test_the_defaults(self):
        r = parse_speech_request({"input": "hello"})
        self.assertEqual(r["voice"], "tara")
        self.assertEqual(r["response_format"], "wav")
        self.assertEqual(r["content_type"], "audio/wav")
        self.assertEqual(r["speed"], 1.0)
        self.assertFalse(r["stream"])

    def test_the_refusals(self):
        self.assertIn("non-empty string", refused({}))
        self.assertIn("maximum length of 4096", refused({"input": "x" * 4097}))
        self.assertIn("voice", refused({"input": "hi", "voice": "  "}))
        self.assertIn("unsupported format 'MP3'", refused({"input": "hi", "response_format": "MP3"}))
        self.assertIn("0.25 and 4.0", refused({"input": "hi", "speed": 0.2}))
        self.assertIn("0.25 and 4.0", refused({"input": "hi", "speed": 4.1}))
        self.assertIn("expected a finite number", refused({"input": "hi", "speed": True}))
        self.assertIn("boolean", refused({"input": "hi", "stream": "yes"}))
        self.assertIn("'json'", refused({"input": "hi", "stream_format": "json"}))

    def test_asking_to_stream_picks_a_format(self):
        r = parse_speech_request({"input": "hi", "stream_format": "sse"})
        self.assertTrue(r["stream"])
        self.assertEqual(r["stream_format"], "sse")


class Wav(unittest.TestCase):
    def test_the_header_names_the_data_size(self):
        h = wav_header(24000, 1, 16, 96000)
        self.assertEqual(len(h), 44)
        self.assertEqual(struct.unpack_from("<I", h, 40)[0], 96000)      # data bytes
        self.assertEqual(struct.unpack_from("<I", h, 28)[0], 48000)      # byte rate

    def test_a_streaming_header_covers_the_unknown_length(self):
        h = wav_header(data_bytes=0xFFFFFFFF)
        self.assertEqual(struct.unpack_from("<I", h, 4)[0], 0xFFFFFFFF)  # the RIFF size itself

    def test_the_float_samples_are_clamped_and_rounded(self):
        self.assertEqual(pcm16_from_floats([0.0, 1.0, -1.0, 2.0]).hex(), "0000ff7f0180ff7f")
        self.assertEqual(struct.unpack("<h", pcm16_from_floats([0.999999]))[0], 32767)
        self.assertEqual(struct.unpack("<h", pcm16_from_floats([float("nan")]))[0], 0)
        self.assertEqual(struct.unpack("<h", pcm16_from_floats([float("-inf")]))[0], 0)
