# Comfy Bridge — Python + uv Implementation Plan

> For Hermes: verify protocol, worker, and CLI against the existing Go acceptance scope.

**Goal:** Replace Go with Python and uv while retaining local smoke and private SSH relay modes. Keep the Go revision in Git history; deliver a source archive without credentials or virtualenv.

**Architecture:** `comfy_bridge/common.py` owns bounded JSON, graph validation, endpoints and confined PNG handling. `relay.py` exposes POST operator commands and a single authenticated WebSocket worker; one receiver, one in-flight request, fence the socket before timeout reuse. `worker.py` owns local API operations and job identity across reconnects; `__main__.py` provides init/relay/worker/ctl/smoke. Python 3.13, aiohttp, Pillow and uv.lock.

1. Test origin/auth, graph policy, lifecycle and reconnect in `tests/`. Confirm editor readback precedes submit; unknown and duplicate IDs cannot mutate ComfyUI; return only scoped PNG outputs.
2. Exercise socket expiry and reconnect with real loopback transport. Add `smoke` with ephemeral relay, a running ComfyUI, and exact saved workflow readback; test CLI against a disposable fixture.
3. Verify locked dependencies, CLI, smoke fixture and archive extraction. Keep Go revisions accessible, perform local commit only, no publication or persistent services.
