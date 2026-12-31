"""Seam 1: clean_text(text) from the executed notebook."""

import unittest

from notebook_loader import clean_text_from_notebook


class CleanTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean_text = staticmethod(clean_text_from_notebook())

    def test_clean_text_lowercases_html_punctuation_and_stopwords(self):
        self.assertEqual(
            self.clean_text("The Movie is GREAT! <br /> I loved it."),
            "movie great loved",
        )

    def test_clean_text_keeps_only_letters_and_spaces(self):
        self.assertEqual(self.clean_text("Hello, WORLD!!! 123"), "hello world")

    def test_clean_text_removes_html_tags_before_other_filters(self):
        self.assertEqual(
            self.clean_text("<p>Not bad</p> but the plot was slow."),
            "bad plot slow",
        )

    def test_clean_text_returns_the_same_result_when_called_twice(self):
        text = "The Movie is GREAT! <br /> I loved it."
        first = self.clean_text(text)
        second = self.clean_text(text)
        self.assertEqual(first, "movie great loved")
        self.assertEqual(second, first)
