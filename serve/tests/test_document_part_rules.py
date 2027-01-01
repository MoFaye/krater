"""What a `document`/`file` part is and how it is turned into message content, before any parse.

    python -m pytest serve/tests/test_document_part_rules.py -q
"""
from __future__ import annotations

import unittest

from serve.api.documents import _given, _url_name, expand_documents, has_document, is_document


def doc(data: str = "T", **kw) -> dict:
    block = {"type": "document", "source": {"type": "text", "data": data}}
    return {**block, **kw}


class Recognise(unittest.TestCase):
    def test_the_three_part_names_are_documents_and_nothing_else_is(self):
        for name in ("document", "file", "input_file"):
            self.assertTrue(is_document({"type": name}), name)
            self.assertFalse(is_document({"type": "text"}))
            self.assertFalse(is_document({"type": name.upper()}), "the names are lower case")
        self.assertFalse(is_document("document"), "a bare string is content, not a part")
        self.assertFalse(is_document(None))

    def test_content_counts_a_part_inside_a_list_only(self):
        self.assertTrue(has_document([{"type": "text", "text": "hi"}, doc()]))
        self.assertFalse(has_document([{"type": "text", "text": "hi"}]))
        self.assertFalse(has_document(doc()), "a bare document is not content that holds one")
        self.assertFalse(has_document("a string"))
        self.assertFalse(has_document(None))


class Names(unittest.TestCase):
    def test_a_name_is_what_a_string_gives(self):
        self.assertEqual(_given("report.pdf"), "report.pdf")
        self.assertEqual(_given(""), "", "an empty string is no name either")
        self.assertEqual(_given(7), "", "a non-string is no name")
        self.assertEqual(_given(None), "")

    def test_the_name_a_url_or_path_ends_in(self):
        for url, want in [("https://example.com/x/a.tar.gz", "a.tar.gz"),
                          ("file:///c/a/x.png", "x.png"),
                          ("/abs/path/", "path"),
                          ("C:/Users/solim/", "solim"),
                          ("no-ext", "no-ext"),
                          ("", "document"),
                          ("smtp://", "document")]:
            with self.subTest(url=url):
                self.assertEqual(_url_name(url), want)


class Expand(unittest.TestCase):
    def test_a_document_between_other_parts_is_set_off_by_blank_lines(self):
        out = expand_documents([{"type": "text", "text": "a"}, doc("T"), {"type": "text", "text": "b"}])
        self.assertEqual([p["text"] for p in out],
                         ["a", '\n\n<document name="document">\nT\n</document>\n\n', "b"])

    def test_a_sole_document_gives_no_leading_blank(self):
        out = expand_documents([doc("T")])
        self.assertEqual([p["text"] for p in out], ['<document name="document">\nT\n</document>'])

    def test_a_content_document_keeps_its_blocks_between_header_and_closer(self):
        body = [{"type": "text", "text": "para"}, {"type": "image", "source": {"type": "b64"}}]
        out = expand_documents([{"type": "document", "source": {"type": "content", "content": body}}])
        self.assertEqual([p["type"] for p in out], ["text", "text", "image", "text"])
        self.assertEqual(out[0]["text"], '<document name="document">\n')
        self.assertEqual(out[1]["text"], "para")
        self.assertEqual(out[3]["text"], "\n</document>")

    def test_the_refusals(self):
        for part, why in [
            ({"type": "file"}, "needs a \"file\" object"),
            ({"type": "file", "file": {}}, "needs file_data"),
            ({"type": "file", "file": {"file_id": "abc"}}, "keeps no files"),
            ({"type": "document", "source": {}}, "needs a source object"),
            ({"type": "document", "source": {"type": "url"}}, "needs source.url"),
            ({"type": "document", "source": {"type": "content", "content": object()}}, "text and image blocks"),
        ]:
            with self.subTest(part=part):
                with self.assertRaises(ValueError, msg=str(why)):
                    expand_documents([part])


if __name__ == "__main__":
    unittest.main()
