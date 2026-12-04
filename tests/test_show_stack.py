"""Offline regression tests for model-stack-show/scripts/show_stack.py.

Run with the Hermes venv python (hermes_cli.config needs PyYAML):
  "${HERMES_HOME:-$HOME/.hermes}/hermes-agent/venv/bin/python" -m unittest discover \
      -s "$(dirname "$0")" -v

No network: urllib.request.urlopen is always mocked for --live tests.
"""
import copy
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import show_stack  # noqa: E402


CATALOG = {
    "data": [
        {"id": "google/gemini-4-hydrogen",
         "pricing": {"prompt": "0.000001", "completion": "0.000002"},
         "context_length": 1000000},
        {"id": "openai/gpt-6.2-sol",
         "pricing": {"prompt": "0.000003", "completion": "0.000004"},
         "context_length": 400000},
        # Deliberately also lists the custom-provider alias model: the script
        # must not consult the OpenRouter catalog for non-OpenRouter rows.
        {"id": "meta-llama/llama-3.1-70b", "pricing": {}, "context_length": 128000},
    ]
}


def make_cfg():
    return copy.deepcopy({
        "model": {
            "default": "google/gemini-4-hydrogen",
            "provider": "openrouter",
            "aliases": {
                "sol": {"model": "openai/gpt-6.2-sol", "provider": "openrouter"},
                "ds": {"model": "deepseek/deepseek-v4.1-flash-1017"},  # inherits provider
                "flash": "openrouter/deepseek/deepseek-v4-flash",      # string w/ provider
                "bare": "gpt-x",                                       # bare string
                "local": {"model": "meta-llama/llama-3.1-70b", "provider": "custom"},
                "bad": {},
                "weird": ["not", "a", "target"],
            },
        },
        "agent": {"reasoning_effort": "high"},
        "delegation": {
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": "openrouter",
            "reasoning_effort": "medium",
            "max_concurrent_children": 8,
            "max_spawn_depth": 1,
        },
        "auxiliary": {
            "openrouter_model": "openai/gpt-6-luna",
            "compression": {"provider": "openrouter", "model": "google/gemini-4-hydrogen"},
            "review": {"provider": "openrouter", "model": "anthropic/claude-opus-5.5"},
            "title_generation": {"enabled": True},
            "vision": {"provider": "openrouter", "model": "anthropic/claude-haiku-5.5",
                       "reasoning_effort": "low"},
        },
        "fallback_model": {"model": "openai/gpt-5-mini", "provider": "openrouter"},
        "tts": {"provider": "openai", "openai": {"voice": "alloy"}},
        "stt": {"enabled": True, "local": {"model": "base"}},
    })


class FakeResponse:
    def __init__(self, payload):
        self._buf = json.dumps(payload).encode()

    def read(self, *args):
        return self._buf

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def fake_urlopen(payload, calls=None):
    def _open(url, timeout=None):
        if calls is not None:
            calls.append((url, timeout))
        return FakeResponse(payload)
    return _open


def run_main(cfg, argv, urlopen=None):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(show_stack, "load_config_readonly", return_value=cfg):
        opener = urlopen or (lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
        with mock.patch.object(show_stack.urllib.request, "urlopen", side_effect=opener):
            with redirect_stdout(out), redirect_stderr(err):
                rc = show_stack.main(argv)
    return rc, out.getvalue(), err.getvalue()


def rows_by_slot(rows):
    return {r["slot"]: r for r in rows}


class AliasShapeTests(unittest.TestCase):
    def test_mapping_with_provider(self):
        self.assertEqual(show_stack.alias_fields(
            {"model": "openai/gpt-6.2-sol", "provider": "openrouter"}, "fallback"),
            ("openai/gpt-6.2-sol", "openrouter", ""))

    def test_mapping_without_provider_inherits_default(self):
        self.assertEqual(show_stack.alias_fields({"model": "deepseek/x"}, "openrouter"),
                         ("deepseek/x", "openrouter", ""))

    def test_mapping_without_provider_never_inherits_without_model(self):
        self.assertEqual(show_stack.alias_fields({"provider": "openrouter"}, "openrouter"),
                         ("", "", "INVALID alias (mapping has no model)"))

    def test_mapping_ignores_secret_fields(self):
        model, provider, note = show_stack.alias_fields(
            {"model": "m", "provider": "p", "api_key": "sk-secret", "key_env": "K"})
        self.assertEqual((model, provider, note), ("m", "p", ""))
        self.assertNotIn("secret", model + provider)

    def test_string_with_provider_prefix(self):
        self.assertEqual(show_stack.alias_fields("deepseek/deepseek-v4-flash", "openrouter"),
                         ("deepseek-v4-flash", "deepseek", ""))

    def test_string_without_provider_prefix(self):
        self.assertEqual(show_stack.alias_fields("gpt-x", "openrouter"),
                         ("gpt-x", "openrouter", ""))

    def test_string_keeps_extra_slashes_in_model(self):
        self.assertEqual(show_stack.alias_fields("openrouter/anthropic/claude-opus", "x"),
                         ("anthropic/claude-opus", "openrouter", ""))

    def test_empty_string_is_invalid(self):
        self.assertEqual(show_stack.alias_fields("  ", "openrouter"),
                         ("", "", "INVALID alias (empty)"))

    def test_other_types_are_invalid(self):
        model, provider, note = show_stack.alias_fields(["a"], "openrouter")
        self.assertEqual((model, provider), ("", ""))
        self.assertEqual(note, "INVALID alias (list)")


class RowBuildTests(unittest.TestCase):
    def setUp(self):
        self.rows = show_stack.build_rows(make_cfg())
        self.by_slot = rows_by_slot(self.rows)

    def test_structured_aliases_render_model_and_provider(self):
        sol = self.by_slot["alias:sol"]
        self.assertEqual(sol["model"], "openai/gpt-6.2-sol")
        self.assertEqual(sol["provider"], "openrouter")

    def test_structured_alias_without_provider_uses_model_provider(self):
        self.assertEqual(self.by_slot["alias:ds"]["provider"], "openrouter")

    def test_string_alias_splits_provider_prefix(self):
        flash = self.by_slot["alias:flash"]
        self.assertEqual(flash["model"], "deepseek/deepseek-v4-flash")
        self.assertEqual(flash["provider"], "openrouter")

    def test_bare_string_alias_uses_default_provider(self):
        bare = self.by_slot["alias:bare"]
        self.assertEqual(bare["model"], "gpt-x")
        self.assertEqual(bare["provider"], "openrouter")

    def test_invalid_aliases_are_not_raw_objects(self):
        self.assertEqual(self.by_slot["alias:bad"]["model"], "(unset)")
        self.assertEqual(self.by_slot["alias:bad"]["note"],
                         "INVALID alias (mapping has no model)")
        self.assertEqual(self.by_slot["alias:weird"]["model"], "(unset)")
        self.assertEqual(self.by_slot["alias:weird"]["note"], "INVALID alias (list)")

    def test_alias_targets_are_always_strings(self):
        for row in self.rows:
            self.assertIsInstance(row["model"], str, row["slot"])
            self.assertIsInstance(row["provider"], str, row["slot"])

    def test_aliases_are_json_serializable(self):
        json.dumps(self.rows)


class LiveTests(unittest.TestCase):
    def test_live_annotates_aliases_and_main(self):
        cfg = make_cfg()
        calls = []
        rc, out, err = run_main(cfg, ["--live"], fake_urlopen(CATALOG, calls))
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertEqual(calls, [(show_stack.CATALOG_URL, 20)])
        self.assertNotIn("unhashable", err)

        lines = out.splitlines()
        sol_line = next(l for l in lines if l.startswith("alias:sol"))
        self.assertIn("openai/gpt-6.2-sol", sol_line)
        self.assertIn("in $3.00/M out $4.00/M ctx 400000", sol_line)
        self.assertIn("openrouter", sol_line)

        main_line = next(l for l in lines if l.startswith("main"))
        self.assertIn("in $1.00/M out $2.00/M ctx 1000000", main_line)

    def test_live_not_listed_for_missing_openrouter_ids(self):
        rc, out, _ = run_main(make_cfg(), ["--live"], fake_urlopen(CATALOG))
        self.assertEqual(rc, 0)
        for slot in ("alias:flash", "alias:ds", "delegation", "aux:vision"):
            line = next(l for l in out.splitlines() if l.startswith(slot))
            self.assertIn("NOT LISTED on OpenRouter", line, slot)

    def test_live_skips_non_openrouter_entries(self):
        rc, out, _ = run_main(make_cfg(), ["--live"], fake_urlopen(CATALOG))
        self.assertEqual(rc, 0)
        local = next(l for l in out.splitlines() if l.startswith("alias:local"))
        self.assertIn("n/a (not OpenRouter)", local)
        self.assertNotIn("NOT LISTED", local)

    def test_live_skips_unset_and_unsplittable_models(self):
        rows = show_stack.build_rows(make_cfg())
        show_stack.annotate_live(rows, {x["id"]: x for x in CATALOG["data"]})
        by_slot = rows_by_slot(rows)
        self.assertNotIn("live", by_slot["aux:title_generation"])
        self.assertNotIn("live", by_slot["alias:bare"])  # bare id, no catalog match attempted

    def test_live_fetch_failure_warns_and_still_renders(self):
        def boom(url, timeout=None):
            raise OSError("network down")
        rc, out, err = run_main(make_cfg(), ["--live"], boom)
        self.assertEqual(rc, 0)
        self.assertIn("WARNING: live catalog fetch failed: network down", err)
        self.assertIn("SLOT", out)
        self.assertIn("alias:sol", out)
        self.assertIn("openai/gpt-6.2-sol", out)


class OutputModeTests(unittest.TestCase):
    def test_json_mode_is_valid_and_shaped(self):
        rc, out, err = run_main(make_cfg(), ["--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        rows = json.loads(out)
        by_slot = rows_by_slot(rows)
        self.assertEqual(by_slot["alias:sol"]["model"], "openai/gpt-6.2-sol")
        self.assertEqual(by_slot["alias:sol"]["provider"], "openrouter")
        self.assertEqual(by_slot["alias:ds"]["provider"], "openrouter")
        self.assertEqual(by_slot["alias:bad"]["note"],
                         "INVALID alias (mapping has no model)")
        self.assertNotIn("vendors:", out)

    def test_table_mode_has_expected_columns_and_summary(self):
        rc, out, err = run_main(make_cfg(), [])
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        header = out.splitlines()[0]
        for col in ("SLOT", "MODEL", "PROVIDER", "EFFORT", "PIN", "NOTE"):
            self.assertIn(col, header)
        self.assertNotIn("LIVE", header)

        self.assertIn("vendors: 4 (anthropic, deepseek, google, openai)", out)
        self.assertIn("2 x google/gemini-4-hydrogen", out)
        # aliases are excluded from per-model counts even though they are listed
        self.assertNotIn("x deepseek/deepseek-v4-flash", out)
        self.assertIn("WARN unpinned Anthropic aux slots", out)
        self.assertIn("aux:review", out)
        self.assertIn("aux:vision", out)

    def test_vendor_count_ignores_aliases(self):
        cfg = make_cfg()
        rows = show_stack.build_rows(cfg)
        text = io.StringIO()
        with redirect_stdout(text):
            show_stack.print_summary(rows)
        self.assertIn("vendors: 4 (anthropic, deepseek, google, openai)", text.getvalue())


class EmptyConfigTests(unittest.TestCase):
    def test_empty_config_does_not_crash(self):
        rc, out, _ = run_main({}, [])
        self.assertEqual(rc, 0)
        self.assertIn("vendors: 0 ()", out)

    def test_null_default_model_does_not_crash(self):
        rc, out, err = run_main({"model": {"default": None}}, [])
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertIn("vendors: 0 ()", out)

    def test_malformed_live_catalog_warns_without_crashing(self):
        bad_catalog = {"data": [{"id": "google/gemini-4-hydrogen", "pricing": {"prompt": "bad"}}]}
        rc, out, err = run_main(make_cfg(), ["--live"], fake_urlopen(bad_catalog))
        self.assertEqual(rc, 0)
        self.assertIn("WARNING: live catalog fetch failed:", err)
        self.assertIn("SLOT", out)

    def test_aliases_not_a_mapping_is_ignored(self):
        cfg = make_cfg()
        cfg["model"]["aliases"] = ["not", "a", "map"]
        rows = show_stack.build_rows(cfg)
        self.assertFalse([r for r in rows if r["slot"].startswith("alias:")])


class LiveConfigSmokeTest(unittest.TestCase):
    """Run the live script against the real ~/.hermes/config.yaml, no --live."""

    def test_real_config_renders_structured_aliases(self):
        import subprocess
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "show_stack.py")],
            capture_output=True, text=True, timeout=60, cwd=str(SCRIPTS_DIR),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertNotIn("{'model'", proc.stdout)
        self.assertIn("SLOT", proc.stdout)
        alias_lines = [l for l in proc.stdout.splitlines() if l.startswith("alias:")]
        for line in alias_lines:
            self.assertNotIn("{", line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
