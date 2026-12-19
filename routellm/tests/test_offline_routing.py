import asyncio
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from routellm.controller import Controller, RoutingError
from routellm.routers import embeddings

# Install the guard before importing RouteLLM in a fresh interpreter. Record
# attempts even if a library catches the exception and falls back to a cache.
OFFLINE_EXAMPLE = """
import runpy
import sys

attempts = []

def guard(event, args):
    if event.startswith("socket."):
        attempts.append(event)
        raise AssertionError(event)

sys.addaudithook(guard)
runpy.run_module("examples.route_offline", run_name="__main__")
if attempts:
    raise AssertionError(attempts)
heavy = {"openai", "litellm", "torch", "transformers", "datasets", "huggingface_hub"}
if heavy.intersection(sys.modules):
    raise AssertionError(heavy.intersection(sys.modules))
"""


class OfflineRoutingTests(unittest.TestCase):
    def test_documented_example_without_keys_or_network(self):
        for flags, size, expected in [(["-S"], 49, "weak"), ([], 50, "strong")]:
            with self.subTest(flags=flags, size=size):
                result = subprocess.run(
                    [sys.executable, *flags, "-c", OFFLINE_EXAMPLE, "x" * size],
                    cwd=Path(__file__).resolve().parents[2],
                    env={},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)

    def test_length_score_and_threshold(self):
        client = Controller(["length"], "a", "b")
        score = client.routers["length"].calculate_strong_win_rate
        self.assertEqual(score(""), 0)
        self.assertEqual(score("é" * 500), 0.5)
        self.assertEqual(score("x" * 1001), 1)
        self.assertEqual(client.route("é" * 500, "length", 0.5), "a")
        with self.assertRaises(RoutingError):
            client.route("hello", "length", 1.1)
        with self.assertRaises(TypeError):
            client.route([], "length", 0.5)

    def test_invalid_length_config(self):
        for value in (0, -1, True, 0.5, "100"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Controller(
                    ["length"], "a", "b", {"length": {"full_score_chars": value}}
                )

    def test_generation_keeps_sync_and_async_interfaces(self):
        client = Controller(["random", "length"], "a", "b", api_base="local")
        messages = [{"role": "user", "content": "hello"}]
        backend = Mock(acompletion=AsyncMock())
        with patch.dict(sys.modules, litellm=backend), patch(
            "random.uniform", return_value=0.75
        ):
            client.chat.completions.create(model="router-random-0.5", messages=messages)
            asyncio.run(
                client.chat.completions.acreate(
                    router="length", threshold=0.5, messages=messages
                )
            )
        backend.completion.assert_called_once_with(
            model="a", messages=messages, api_base="local", api_key=None
        )
        backend.acompletion.assert_awaited_once_with(
            model="b", messages=messages, api_base="local", api_key=None
        )

    @unittest.skipUnless(
        all(
            find_spec(name)
            for name in ("fastapi", "shortuuid", "uvicorn", "yaml", "tqdm", "pandas")
        ),
        "Requires the server dependencies",
    )
    def test_server_starts_without_provider_sdks(self):
        # Exercise a fresh server import even if the HTTP tests already started it.
        startup = """
import asyncio
import sys
sys.modules["openai"] = sys.modules["litellm"] = None
from routellm import openai_server as server

async def start():
    async with server.lifespan(server.app):
        client = server.CONTROLLER
        assert client.route("hello", "length", 0.5) == client.model_pair.weak

asyncio.run(start())
"""
        subprocess.run(
            [sys.executable, "-c", startup, "--routers", "length"],
            cwd=Path(__file__).resolve().parents[2],
            env={},
            check=True,
            timeout=30,
        )

    def test_embedding_client_is_lazy_and_reused(self):
        embeddings._get_client.cache_clear()
        self.addCleanup(embeddings._get_client.cache_clear)
        provider = Mock()
        with patch.dict(sys.modules, openai=provider):
            client = Controller(["length"], "a", "b")
            client.route("hello", "length", 0.5)
            provider.OpenAI.assert_not_called()
            create = provider.OpenAI.return_value.embeddings.create
            create.return_value.data = [Mock(embedding=[0.1])]
            for _ in range(2):
                self.assertEqual(embeddings.get_embedding("hello", "model"), [0.1])
            create.assert_called_with(input=["hello"], model="model")
            provider.OpenAI.assert_called_once_with()
