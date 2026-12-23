import asyncio
import time
import unittest
from contextlib import suppress
from unittest.mock import patch

from aiohttp import web
from comfy_bridge.__main__ import invoke, run_oidc_worker, serve_app
from comfy_bridge.common import BridgeError, session
from comfy_bridge.oidc import WorkerGrant
from comfy_bridge.relay import Relay
from comfy_bridge.worker import Worker
from test_bridge import ComfyFixture, JOB, OPERATOR_TOKEN, submit


class RenewalTests(unittest.IsolatedAsyncioTestCase):
    async def test_rotation_finishes_inflight_submit_and_keeps_job_without_browser(self):
        now = int(time.time())
        original = WorkerGrant("fixture-first-access", "fixture-first-refresh", "subject", "sid", now + 62, now + 500)
        renewed = WorkerGrant("fixture-next-access", "fixture-next-refresh", "subject", "sid", now + 180, now + 500)
        started_second = asyncio.Event()
        fixture = ComfyFixture()
        fixture.release_receipt.clear()
        calls = []

        async def auth(token):
            if token == original.access:
                return original.expires
            if token == renewed.access:
                started_second.set()
                return renewed.expires
            raise web.HTTPUnauthorized()

        class Idp:
            async def renew(self, old):
                calls.append("renew")
                if old is not original:
                    raise AssertionError("unexpected second renewal")
                return renewed

        async def login(_):
            calls.append("browser")
            self.assertEqual(calls, ["browser"])
            return original

        relay = Relay(OPERATOR_TOKEN, None, worker_auth=auth)
        async with session() as http, serve_app(fixture.app) as comfy, serve_app(relay.app) as url:
            worker = Worker(comfy, http)
            with patch("comfy_bridge.worker.RELAY", url):  # Real sockets; test-only trust origin.
                task = asyncio.create_task(run_oidc_worker(worker, url, Idp(), login=login))
                call = None
                try:
                    async with asyncio.timeout(8):
                        while relay.peer is None or not relay.peer.ready:
                            self.assertFalse(task.done())
                            await asyncio.sleep(.01)
                        await fixture.progress_ready.wait()
                        progress_socket = fixture.progress_ws
                        call = asyncio.create_task(invoke(http, url, OPERATOR_TOKEN, submit()))
                        await fixture.prompt_committed.wait()
                        await asyncio.sleep(max(0, original.renew_at - time.time()) + .04)
                        self.assertFalse(started_second.is_set(), "rotated while submit receipt was in flight")
                        fixture.release_receipt.set()
                        self.assertEqual((await call)["state"], "pending")
                        await started_second.wait()
                        while relay.peer is None or not relay.peer.ready or relay.peer.expires != renewed.expires:
                            self.assertFalse(task.done())
                            await asyncio.sleep(.01)
                        receipt = await invoke(http, url, OPERATOR_TOKEN, {"op": "status", "id": JOB})
                        self.assertEqual(receipt["state"], "in_progress")
                        self.assertEqual(len(fixture.prompts), 1)
                        self.assertEqual(calls, ["browser", "renew"])
                        self.assertIs(fixture.progress_ws, progress_socket)
                finally:
                    fixture.release_receipt.set()
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                    if call is not None and not call.done():
                        call.cancel()
                        with suppress(asyncio.CancelledError):
                            await call

    async def test_ambiguous_rotation_never_retries_old_refresh(self):
        now = int(time.time())
        grant = WorkerGrant("access", "one-use-refresh", "owner", "sid", now + 80, now + 360)
        events = []

        class EndOfTest(Exception):
            pass

        class WorkerFixture:
            async def monitor(self):
                await asyncio.Event().wait()

            async def serve(self, base, access, **kwargs):
                events.append("serve")

        class IdpFixture:
            async def renew(self, previous):
                self.assert_previous(previous)
                events.append("renew")
                raise BridgeError("reply was lost")

            def assert_previous(self, previous):
                if previous is not grant:
                    raise AssertionError("unexpected credential")

        async def login(_):
            events.append("login")
            if events.count("login") > 1:
                raise EndOfTest
            return grant

        with self.assertRaises(EndOfTest):
            await run_oidc_worker(WorkerFixture(), "https://example.invalid", IdpFixture(), login=login)
        self.assertEqual(events, ["login", "serve", "renew", "login"])
