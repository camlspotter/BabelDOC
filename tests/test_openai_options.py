import unittest
from types import SimpleNamespace
from unittest.mock import patch

from babeldoc.document_il.translator.translator import OpenAITranslator


class TestOpenAIOptions(unittest.TestCase):
    def make_translator(self, model="gpt-4.1-nano", effort=None):
        return OpenAITranslator("jp", "en", model, api_key="test", reasoning_effort=effort)

    def test_default_preserves_temperature(self):
        translator = self.make_translator()
        self.assertEqual(translator.options, {"temperature": 0})
        self.assertNotIn("reasoning_effort", translator.cache.params)

    def test_both_api_paths_receive_reasoning(self):
        with patch("babeldoc.document_il.translator.translator.openai.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="English"))], usage=None
            )
            translator = self.make_translator("gpt-5", "low")
            self.assertEqual(translator.do_translate("日本語"), "English")
            self.assertEqual(translator.do_llm_translate("日本語"), "English")
            for call in client.return_value.chat.completions.create.call_args_list:
                self.assertEqual(call.kwargs["model"], "gpt-5")
                self.assertEqual(call.kwargs["reasoning_effort"], "low")
                self.assertNotIn("temperature", call.kwargs)

    def test_reasoning_changes_cache_key(self):
        low = self.make_translator("gpt-5", "low")
        high = self.make_translator("gpt-5", "high")
        self.assertNotEqual(low.cache.translate_engine_params, high.cache.translate_engine_params)

    def test_reasoning_model_without_explicit_effort_omits_temperature(self):
        self.assertEqual(self.make_translator("gpt-5").options, {})

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            self.make_translator(effort="invalid")
        with self.assertRaises(ValueError):
            self.make_translator(model="")
