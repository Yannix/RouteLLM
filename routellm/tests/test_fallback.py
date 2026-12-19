import asyncio
import json
import sys
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from routellm.controller import Controller
from routellm.fallback import DeadlineExceeded

REQUEST = {
    "model": "router-length-0.5",
    "messages": [{"role": "user", "content": "hi"}],
}


def controller(model="strong", timeout=10):
    return Controller(
        ["length"],
        "strong",
        "weak",
        config={"fallback": {"model": model, "timeout": timeout}},
    )


class ProviderError(Exception):
    def __init__(self, status):
        super().__init__("private provider details")
        self.status_code = status


def response(model):
    return SimpleNamespace(
        model_dump=lambda: {"model": model},
        model_dump_json=lambda: json.dumps({"model": model}),
    )


async def chunks(*items):
    for item in items:
        if isinstance(item, Exception):
            raise item
        yield response(item)


class FallbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sync = Mock()
        self.generate = AsyncMock()
        provider = SimpleNamespace(completion=self.sync, acompletion=self.generate)
        modules = patch.dict(sys.modules, litellm=provider)
        modules.start()
        self.addCleanup(modules.stop)

    def test_config_rejects_unknown_destination_and_bad_budget(self):
        for model, seconds in [
            ("third", 1),
            ("strong", 0),
            ("strong", -1),
            ("strong", True),
            ("strong", float("nan")),
            ("strong", float("inf")),
        ]:
            with self.subTest(model=model, seconds=seconds), self.assertRaises(
                ValueError
            ):
                controller(model, seconds)

    async def test_primary_success(self):
        self.generate.return_value = "ok"
        result = await controller().chat.completions.acreate(**REQUEST)
        self.assertEqual(result, "ok")
        self.generate.assert_awaited_once()
        self.assertEqual(self.generate.await_args.kwargs["model"], "weak")

    async def test_shared_deadline_includes_routing_and_both_calls(self):
        with patch("routellm.fallback.monotonic", return_value=100) as now:
            client = controller()

            def score(prompt):
                now.return_value += 2
                return 0.1

            client.routers["length"].calculate_strong_win_rate = score

            async def generate(**kw):
                if kw["model"] == "weak":
                    now.return_value += 3
                    raise TimeoutError()
                return "ok"

            self.generate.side_effect = generate
            result = await client.acompletion(
                **REQUEST,
                temperature=0.2,
                fallbacks=["third"],
                context_window_fallback_dict={"weak": "third"},
                model_list=[{"model_name": "third"}],
                num_retries=3,
            )
        self.assertEqual(result, "ok")
        calls = [call.kwargs for call in self.generate.await_args_list]
        self.assertEqual(
            [(c["model"], c["timeout"]) for c in calls], [("weak", 4), ("strong", 5)]
        )
        for call in calls:
            self.assertEqual(call["temperature"], 0.2)
            self.assertEqual(call["messages"], REQUEST["messages"])
            self.assertEqual(call["fallbacks"], [])
            self.assertEqual(call["context_window_fallback_dict"], {})
            self.assertIsNone(call["model_list"])
            self.assertEqual(call["num_retries"], 0)
            self.assertEqual(call["max_retries"], 0)

    async def test_hung_primary_is_cancelled_and_backup_gets_time(self):
        cancelled = asyncio.Event()
        release = asyncio.Event()

        async def generate(**kw):
            if kw["model"] == "weak":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
                    await release.wait()  # Slow cleanup must not hold up the backup.
            return "backup"

        self.generate.side_effect = generate
        try:
            result = await asyncio.wait_for(
                controller(timeout=0.5).acompletion(**REQUEST), 2
            )
        finally:
            release.set()
        self.assertEqual(result, "backup")
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.generate.await_count, 2)

    async def test_caller_cancellation_never_switches(self):
        started = asyncio.Event()

        async def generate(**kw):
            started.set()
            await asyncio.Event().wait()

        self.generate.side_effect = generate
        task = asyncio.create_task(controller().acompletion(**REQUEST))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.generate.assert_awaited_once()

    async def test_expired_budget_never_starts_backup(self):
        with patch("routellm.fallback.monotonic", return_value=100) as now:

            def expired(**kw):
                now.return_value += 10
                raise TimeoutError()

            self.generate.side_effect = expired
            with self.assertRaises(DeadlineExceeded):
                await controller().acompletion(**REQUEST)
        self.generate.assert_awaited_once()

    async def test_second_failure_is_final(self):
        self.generate.side_effect = [ProviderError(503), ProviderError(502)]
        with self.assertRaises(ProviderError) as failure:
            await controller().acompletion(**REQUEST)
        self.assertEqual(failure.exception.status_code, 502)
        self.assertEqual(self.generate.await_count, 2)

    async def test_no_retry_on_auth_validation_or_unclassified_error(self):
        for error in (
            ProviderError(400),
            ProviderError(401),
            ProviderError(403),
            ProviderError(422),
            ValueError(),
            RuntimeError(),
        ):
            self.generate.reset_mock()
            self.generate.side_effect = error
            with self.subTest(error=error), self.assertRaises(type(error)):
                await controller().acompletion(**REQUEST)
            self.generate.assert_awaited_once()

    async def test_no_backup_on_routing_failure(self):
        client = controller()
        client.routers["length"].route = Mock(side_effect=TimeoutError())
        with self.assertRaises(TimeoutError):
            await client.acompletion(**REQUEST)
        self.generate.assert_not_called()

    async def test_already_on_backup(self):
        self.generate.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            await controller(model="weak").acompletion(**REQUEST)
        self.generate.assert_awaited_once()

    async def test_no_config_preserves_options_and_stream_identity(self):
        client = Controller(["length"], "strong", "weak")
        stream = chunks("weak")
        self.generate.return_value = stream
        result = await client.acompletion(**REQUEST, stream=True)
        self.assertIs(result, stream)
        self.generate.assert_awaited_once_with(
            model="weak",
            messages=REQUEST["messages"],
            stream=True,
            api_base=None,
            api_key=None,
        )
        self.sync.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            client.completion(**REQUEST)
        self.sync.assert_called_once()

    def test_sync_timeout_then_success(self):
        self.sync.side_effect = [TimeoutError(), "backup"]
        self.assertEqual(controller().chat.completions.create(**REQUEST), "backup")
        self.assertEqual(
            [c.kwargs["model"] for c in self.sync.call_args_list], ["weak", "strong"]
        )

    def test_blocked_sync_primary_cannot_consume_the_backup_budget(self):
        release = threading.Event()

        def generate(**kw):
            if kw["model"] == "weak":
                release.wait(timeout=2)
                return "late"
            return "backup"

        self.sync.side_effect = generate
        try:
            self.assertEqual(controller(timeout=0.5).completion(**REQUEST), "backup")
        finally:
            release.set()

    def test_sync_stream_can_only_switch_before_first_chunk(self):
        def broken():
            raise ProviderError(503)
            yield

        def started():
            yield "first"
            raise TimeoutError()

        self.sync.side_effect = [broken(), iter(["backup"]), started()]
        client = controller()
        self.assertEqual(list(client.completion(**REQUEST, stream=True)), ["backup"])
        stream = client.completion(**REQUEST, stream=True)
        self.assertEqual(next(stream), "first")
        with self.assertRaises(TimeoutError):
            next(stream)
        self.assertEqual(self.sync.call_count, 3)

    async def test_stream_deadline_never_resets_after_first_chunk(self):
        with patch("routellm.fallback.monotonic", return_value=100) as now:
            self.generate.return_value = chunks("a", "b", "c")
            stream = await controller().acompletion(**REQUEST, stream=True)
            await stream.__anext__()
            now.return_value += 7
            await stream.__anext__()
            now.return_value += 3
            with self.assertRaises(DeadlineExceeded):
                await stream.__anext__()
        self.generate.assert_awaited_once()


@unittest.skipUnless(
    all(
        find_spec(name)
        for name in (
            "fastapi",
            "httpx",
            "shortuuid",
            "uvicorn",
            "yaml",
            "tqdm",
            "pandas",
        )
    ),
    "Requires the server dependencies",
)
class FallbackAPITests(unittest.IsolatedAsyncioTestCase):
    async def post(self, effects, **options):
        import httpx

        with patch.object(sys, "argv", ["server"]):
            from routellm import openai_server as server

        self.generate = AsyncMock(side_effect=effects)
        provider = SimpleNamespace(acompletion=self.generate)
        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("fallback:\n  model: strong\n  timeout: 10\n")
            args = server.parser.parse_args(
                [
                    "--config",
                    str(config),
                    "--routers",
                    "length",
                    "--strong-model",
                    "strong",
                    "--weak-model",
                    "weak",
                ]
            )
            with patch.object(server, "args", args):
                async with server.app.router.lifespan_context(server.app):
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=server.app),
                        base_url="http://test",
                    ) as client:
                        with patch.dict(sys.modules, litellm=provider):
                            return await client.post(
                                "/v1/chat/completions", json={**REQUEST, **options}
                            )

    async def test_timeout_then_success_uses_only_configured_destination(self):
        result = await self.post(
            [TimeoutError(), response("strong")], fallback_model="third"
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {"model": "strong"})
        self.assertEqual(
            [c.kwargs["model"] for c in self.generate.await_args_list],
            ["weak", "strong"],
        )

    async def test_late_backup_result_is_rejected(self):
        with patch("routellm.fallback.monotonic", return_value=100) as now:

            async def late(**kw):
                if kw["model"] == "weak":
                    raise ProviderError(503)
                now.return_value += 11
                return response("strong")

            result = await self.post(late)
        self.assertEqual(result.status_code, 504)
        self.assertEqual(self.generate.await_count, 2)

    async def test_stream_failure_before_first_fragment(self):
        result = await self.post(
            [chunks(ProviderError(503)), chunks("strong", "more")], stream=True
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(
            result.text,
            'data: {"model": "strong"}\n\ndata: {"model": "more"}\n\ndata: [DONE]\n\n',
        )
        self.assertEqual(self.generate.await_count, 2)

    async def test_stream_failure_after_first_fragment_is_not_replayed(self):
        result = await self.post([chunks("weak", ProviderError(503))], stream=True)
        self.assertIn('data: {"model": "weak"}', result.text)
        self.assertIn('"error"', result.text)
        self.assertNotIn("[DONE]", result.text)
        self.assertNotIn("private provider details", result.text)
        self.generate.assert_awaited_once()
