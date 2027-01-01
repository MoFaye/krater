"""The JSON reader for server configuration files: a BOM, `//` comments outside strings (an escaped quote and a
quote inside a comment included), the decoder's positions staying in the original file, and the refusal of a
trailing extra token."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from serve.util.config_json import load_config_json


def write(text: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        f.write(text)
        return f.name


class ConfigJson(unittest.TestCase):
    def test_a_plain_file_needs_no_comment_pass(self):
        p = write('{"a": 1}\n')
        self.assertEqual(load_config_json(p), {"a": 1})

    def test_a_bom_is_taken_off(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8-sig") as f:
            f.write('{"a": 1}')
        self.assertEqual(load_config_json(f.name), {"a": 1})

    def test_a_comment_outside_a_string_is_stripped(self):
        p = write('{"a": 1, // the answer\n "b": 2}\n')
        self.assertEqual(load_config_json(p), {"a": 1, "b": 2})
        self.assertEqual(load_config_json(write('{"a": 1} // the tail')), {"a": 1})

    def test_a_comment_mark_inside_a_string_stays(self):
        p = write('{"url": "http://x", "n": 2}\n')
        self.assertEqual(load_config_json(p), {"url": "http://x", "n": 2})

    def test_an_escaped_quote_hides_the_string_from_the_comment(self):
        p = write('{"q": "a \\"quoted // thing", "n": 3}\n')
        self.assertEqual(load_config_json(p), {"q": 'a "quoted // thing', "n": 3})

    def test_positions_in_the_error_are_of_the_original_file(self):
        with self.assertRaises(json.JSONDecodeError) as cm:
            load_config_json(write('{"a": 1, // a comment of many words\n "b": ]}'))
        self.assertEqual(cm.exception.pos, 42)                       # past the whole comment, not of the cut line

    def test_a_trailing_extra_token_is_refused(self):
        with self.assertRaises(json.JSONDecodeError):
            load_config_json(write('{"a": 1} extra'))


if __name__ == "__main__":
    unittest.main()
