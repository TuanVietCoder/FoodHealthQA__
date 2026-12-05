"""_call_gemini_with_fallback: 503 thử lại cùng model; GEMINI_STRICT_MODEL=1 không rơi sang model khác."""
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules import pipeline  # noqa: E402

ANSWER = "Natri benzoat có ADI 0–20 mg/kg [JECFA_EVALUATIONS]. SAFETY_LABEL: CAUTION"
UNAVAILABLE = Exception("503 UNAVAILABLE. This model is currently experiencing high demand.")


class _Pool:
    keys = ["k1"]

    def __init__(self):
        self._given = False

    def acquire(self):
        return "k1"

    def record_request(self, key):
        pass

    def mark_exhausted(self, key):
        pass


class GeminiFallbackTests(unittest.TestCase):
    def _run(self, outcomes, env):
        """outcomes: dict model -> list kết quả lần lượt (Exception hoặc chuỗi)."""
        calls = []

        def generate_content(model, contents, config):
            calls.append(model)
            seq = outcomes.get(model, [Exception("404 NOT_FOUND")])
            item = seq[min(sum(1 for c in calls if c == model) - 1, len(seq) - 1)]
            if isinstance(item, Exception):
                raise item
            return types.SimpleNamespace(text=item)

        client = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content))
        fake_genai = types.SimpleNamespace(Client=lambda api_key: client)
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai
        with mock.patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}), \
                mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(pipeline.llm_keys, "get_pool", return_value=_Pool()), \
                mock.patch.object(pipeline.time, "sleep") as sleep:
            for var in ("GEMINI_MODEL", "GEMINI_STRICT_MODEL"):
                if var not in env:
                    os.environ.pop(var, None)
            text = pipeline._call_gemini_with_fallback("p")
        return text, calls, sleep

    def test_503_retries_same_model_before_falling_back(self):
        first = pipeline.PREFERRED_GEMINI_MODELS[0]
        text, calls, sleep = self._run({first: [UNAVAILABLE, UNAVAILABLE, ANSWER]}, {})
        self.assertEqual(text, ANSWER)
        self.assertEqual(calls, [first, first, first])
        self.assertEqual(pipeline.get_last_llm_model(), first)
        self.assertEqual(sleep.call_count, 2)

    def test_strict_model_never_uses_another_model(self):
        env = {"GEMINI_MODEL": "gemini-3.5-flash-lite", "GEMINI_STRICT_MODEL": "1"}
        text, calls, _ = self._run({"gemini-3.5-flash-lite": [UNAVAILABLE], "gemini-3.5-flash": [ANSWER]}, env)
        self.assertIsNone(text)  # hết lượt thử lại -> thất bại, để --resume chạy lại sau
        self.assertEqual(set(calls), {"gemini-3.5-flash-lite"})
        self.assertEqual(len(calls), 1 + len(pipeline.GEMINI_UNAVAILABLE_BACKOFF))

    def test_without_strict_falls_back_after_retries(self):
        first, second = pipeline.PREFERRED_GEMINI_MODELS[:2]
        text, calls, _ = self._run({first: [UNAVAILABLE], second: [ANSWER]}, {})
        self.assertEqual(text, ANSWER)
        self.assertEqual(calls[-1], second)


if __name__ == "__main__":
    unittest.main()
