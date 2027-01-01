"""The server's console line builder: the label padded to a column, the legend it names, and the widths a
`[server] engine ` line keeps its `=` fields at."""
from __future__ import annotations

import unittest

from serve.util.console import LABEL_WIDTH, LEGEND, tagged


class Tagged(unittest.TestCase):
    def test_the_label_is_padded_to_the_eighth_column(self):
        self.assertEqual(LABEL_WIDTH, 8)
        self.assertEqual(tagged("model", "unloaded"), "[server] model    unloaded")
        self.assertEqual(tagged("warning", "low RAM"), "[server] warning  low RAM")
        self.assertEqual(tagged("auto", "x"), "[server] auto     x")        # the relay's fixed width

    def test_a_longer_label_is_not_cut(self):
        self.assertEqual(tagged("engine log", "x"), "[server] engine log x")


class Legend(unittest.TestCase):
    def test_the_legend_names_every_label_the_server_prints(self):
        for label in ("pp", "tg", "c", "acc", "dl", "hit", "pcie"):
            self.assertIn(label, LEGEND)


if __name__ == "__main__":
    unittest.main()
