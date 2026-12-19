"""Opt-in, single generation fallback under one monotonic request deadline."""

import asyncio
import math
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from time import monotonic

# A synchronous router, provider or iterator may ignore its transport timeout.
# Keep the number of blocking operations bounded across requests.
_workers = ThreadPoolExecutor(thread_name_prefix="routellm")
_END = object()


class DeadlineExceeded(TimeoutError):
    pass


def _remaining(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise DeadlineExceeded("Request deadline exceeded")
    return seconds


def _transient(error):
    if isinstance(error, (ValueError, TypeError, PermissionError)):
        return False
    status = getattr(error, "status_code", None)
    if status is not None:
        return status in (408, 429, 502, 503, 504)
    return isinstance(error, (TimeoutError, asyncio.TimeoutError, ConnectionError))


def _submit(deadline, fn, *args):
    def run():
        _remaining(deadline)  # Do not start a queued operation after its deadline.
        return fn(*args)

    return _workers.submit(copy_context().run, run)


def _call(deadline, fn, *args):
    _remaining(deadline)
    future = _submit(deadline, fn, *args)
    if not wait([future], timeout=max(0, deadline - monotonic())).done:
        future.cancel()
        raise DeadlineExceeded("Request deadline exceeded")
    value = future.result()
    _remaining(deadline)
    return value


def _consume_error(task):
    if not task.cancelled():
        task.exception()


async def _acall(deadline, fn, *args):
    _remaining(deadline)
    task = asyncio.ensure_future(fn(*args))
    try:
        # wait_for would also wait for a slow provider's cancellation handler.
        done, _ = await asyncio.wait([task], timeout=_remaining(deadline))
        if not done:
            raise DeadlineExceeded("Request deadline exceeded")
        value = task.result()
        _remaining(deadline)
        return value
    finally:
        if not task.done():
            task.cancel()
            task.add_done_callback(_consume_error)


def _prepare(select):
    model = select()
    import litellm

    return model, litellm


def _options(kwargs, model, deadline):
    timeout = _remaining(deadline)
    requested = kwargs.get("timeout")
    if isinstance(requested, (int, float)) and requested > 0:
        timeout = min(timeout, requested)
    return dict(
        kwargs,
        model=model,
        timeout=timeout,
        num_retries=0,
        max_retries=0,
        fallbacks=[],
        model_list=None,
        context_window_fallback_dict={},
    )


def _generate(fn, kwargs, model, deadline):
    return fn(**_options(kwargs, model, deadline))


def _first(stream):
    iterator = iter(stream)
    return iterator, next(iterator, _END)


async def _anext(iterator):
    try:
        return await iterator.__anext__()
    except StopAsyncIteration:
        return _END


def _close(stream):
    if hasattr(stream, "close"):
        _workers.submit(stream.close)


def _aclose(stream):
    if hasattr(stream, "aclose"):
        task = asyncio.ensure_future(stream.aclose())
        task.add_done_callback(_consume_error)


def _stream(stream, iterator, chunk, deadline):
    try:
        while chunk is not _END:
            _remaining(deadline)
            yield chunk
            chunk = _call(deadline, next, iterator, _END)
    finally:
        _close(stream)


async def _astream(stream, iterator, chunk, deadline):
    try:
        while chunk is not _END:
            _remaining(deadline)
            yield chunk
            chunk = await _acall(deadline, _anext, iterator)
    finally:
        _aclose(stream)


class Fallback:
    def __init__(self, pair, model, timeout):
        if (
            not isinstance(model, str)
            or not model.strip()
            or model not in (pair.strong, pair.weak)
        ):
            raise ValueError("fallback.model must name one of the configured models")
        if (
            type(timeout) not in (float, int)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                "fallback.timeout must be a positive finite number of seconds"
            )
        self.model = model
        self.timeout = timeout

    def _attempts(self, primary, deadline):
        # Reserve half the remaining time for the backup until the first chunk.
        if primary != self.model:
            yield primary, deadline - _remaining(deadline) / 2
        yield self.model, deadline

    def complete(self, select, kwargs):
        deadline = monotonic() + self.timeout
        primary, provider = _call(deadline, _prepare, select)
        for model, end in self._attempts(primary, deadline):
            stream = None
            try:
                response = _call(
                    end, _generate, provider.completion, kwargs, model, end
                )
                if not kwargs.get("stream"):
                    return response
                stream = response
                iterator, first = _call(end, _first, stream)
                return _stream(stream, iterator, first, deadline)
            except Exception as error:
                _close(stream)
                if model == self.model or not _transient(error):
                    raise

    async def acomplete(self, select, kwargs):
        deadline = monotonic() + self.timeout
        primary, provider = await _acall(
            deadline, lambda: asyncio.wrap_future(_submit(deadline, _prepare, select))
        )
        for model, end in self._attempts(primary, deadline):
            stream = None
            try:
                response = await _acall(
                    end, _generate, provider.acompletion, kwargs, model, end
                )
                if not kwargs.get("stream"):
                    return response
                stream = response
                iterator = stream.__aiter__()
                first = await _acall(end, _anext, iterator)
                return _astream(stream, iterator, first, deadline)
            except (Exception, asyncio.CancelledError) as error:
                _aclose(stream)
                if model == self.model or not _transient(error):
                    raise
