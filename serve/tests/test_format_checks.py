"""The pure half of the response-format check: the `json_schema` rules and the Anthropic `output_config.format` alias.

    python -m pytest serve/tests/test_format_checks.py -q
"""
from __future__ import annotations

import unittest

from serve.api.structured import anthropic_format, check_format


def schema_fmt(schema, **kw) -> dict:
    return {"type": "json_schema", "json_schema": {"name": kw.pop("name", "x"), "schema": schema, **kw}}


class CheckFormat(unittest.TestCase):
    def test_what_is_and_is_not_json(self):
        self.assertIs(check_format(None), False)
        self.assertIs(check_format({"type": "text"}), False)
        self.assertIs(check_format({"type": "json_object"}), True)
        self.assertIs(check_format({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}), True)

    def test_the_refusals(self):
        for fmt, why in [
            ([], "must be an object"),
            ("json", "must be an object"),
            ({"type": "array"}, "text, json_object or json_schema"),
            ({"type": "json_schema"}, "needs a schema object"),
            ({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}, "needs a name"),
            ({"type": "json_schema", "json_schema": {"name": "", "schema": {"type": "object"}}}, "needs a name"),
            ({"type": "json_schema", "json_schema": {"name": "x", "strict": "yes", "schema": {"type": "object"}}},
             "strict must be boolean"),
            (schema_fmt({"type": "string"}), "type object at its root"),
            (schema_fmt({"type": "object", "$ref": "https://elsewhere.example/x"}), "only local schema references"),
            (schema_fmt({"type": "object", "a": [{"$dynamicRef": "meta"}]}), "only local schema references"),
        ]:
            with self.subTest(why=why):
                with self.assertRaisesRegex(ValueError, why.split()[-1]):
                    check_format(fmt)

    def test_the_local_reference_forms(self):
        for ref in ("#/$defs/n", "#", "#/properties/a"):
            with self.subTest(ref=ref):
                self.assertIs(check_format(schema_fmt({"type": "object", "$dynamicRef": ref})), True)


class AnthropicFormat(unittest.TestCase):
    fmt = {"type": "json_schema", "schema": {"type": "object"}}

    def test_the_alias_and_the_modern_key_agree(self):
        self.assertEqual(anthropic_format({"output_format": self.fmt}),
                         {"type": "json_schema", "json_schema": {"name": "output", "schema": self.fmt["schema"]}})
        self.assertEqual(anthropic_format({"output_config": {"format": self.fmt}}),
                         anthropic_format({"output_format": self.fmt}))

    def test_output_config_without_a_format_falls_back_to_the_legacy_key(self):
        self.assertIsNone(anthropic_format({"output_config": {}}))
        self.assertEqual(anthropic_format({"output_config": {}, "output_format": self.fmt}),
                         anthropic_format({"output_format": self.fmt}))

    def test_plain_text_and_a_bad_type(self):
        self.assertIsNone(anthropic_format({}))
        with self.assertRaisesRegex(ValueError, "output_format\\.type must be json_schema"):
            anthropic_format({"output_format": {"type": "text"}})
        with self.assertRaisesRegex(ValueError, "output_config\\.format\\.type must be json_schema"):
            anthropic_format({"output_config": {"format": {"type": "text"}}})

    def test_a_bad_schema_is_named_after_the_key_it_came_from(self):
        with self.assertRaisesRegex(ValueError, "output_format schema must have type object"):
            anthropic_format({"output_format": {"type": "json_schema", "schema": {"type": "string"}}})
        with self.assertRaisesRegex(ValueError, "output_config\\.format supports only local schema references"):
            anthropic_format({"output_config": {"format": {"type": "json_schema",
                                                           "schema": {"type": "object", "$ref": "meta"}}}})


if __name__ == "__main__":
    unittest.main()
