import unittest

from Grounding import clean_text, strip_diacritics, normalize_for_lookup


class TestGrounding(unittest.TestCase):

    def test_missing_input(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text(float("nan")), "")

    def test_empty_input(self):
        self.assertEqual(clean_text(""), "")

    def test_whitespace_normalization(self):
        self.assertEqual(clean_text("   \u0628   \u062a   "), "\u0628 \u062a")

    def test_strip_diacritics(self):
        self.assertEqual(
            strip_diacritics("\u0623\u064e\u062d\u0652\u0645\u064e\u062f"),
            "\u0623\u062d\u0645\u062f"
        )

    def test_lookup_normalization(self):
        self.assertEqual(
            normalize_for_lookup("\u0623\u062d\u0645\u062f"),
            "\u0627\u062d\u0645\u062f"
        )

    def test_remove_tatweel(self):
        self.assertEqual(clean_text("\u0628\u0640\u0640\u062a"), "\u0628\u062a")

    def test_remove_non_arabic(self):
        self.assertEqual(clean_text("123 Hello!"), "")

    def test_preserve_diacritics(self):
        self.assertEqual(clean_text("\u0628\u064e"), "\u0628\u064e")

    def test_remove_invisible_characters(self):
        self.assertEqual(clean_text("\u0628\u200b\u062a"), "\u0628\u062a")


if __name__ == "__main__":
    unittest.main()
