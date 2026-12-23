"""Run the private command API and a separate worker-only Caddy upstream."""

import argparse
import asyncio
import ipaddress
import signal
from pathlib import Path

from aiohttp import web

from .__main__ import access_token, serve_app
from .common import BridgeError, UUID, read_file, session
from .oidc import OIDC, worker_expiry
from .relay import Relay


async def deploy(args):
    owner = read_file(args.credentials / "owner.sub", 128).decode("ascii").strip()
    if not UUID.fullmatch(owner):
        raise BridgeError("missing or invalid immutable Authentik owner subject")
    async with session() as http:
        oidc = await OIDC.discover(http)

        async def authenticate(token):
            try:
                claims = await oidc.verify_access(token, owner=owner, check_live=True)
            except BridgeError:
                raise web.HTTPUnauthorized() from None
            return worker_expiry(claims)

        relay = Relay(access_token(args.credentials / "operator.token"), None, worker_auth=authenticate)
        await listen(args, relay)


async def listen(args, relay):
    edge_ip = ipaddress.IPv4Address(args.edge_ip)
    peer_ip = ipaddress.IPv4Address(args.edge_peer)
    if (not edge_ip.is_private or edge_ip.is_loopback or not peer_ip.is_private
            or peer_ip.is_loopback or peer_ip == edge_ip):
        raise ValueError("an explicit private edge interface and distinct Caddy peer are required")

    async def worker_only(request):
        remote = request.transport.get_extra_info("peername") if request.transport else None
        if not remote or remote[0] != str(peer_ip):
            raise web.HTTPForbidden()
        return await relay.connect(request)

    edge = web.Application(client_max_size=4096)
    edge.router.add_get("/v1/worker", worker_only, allow_head=False)
    edge.on_shutdown.append(relay.shutdown)
    runner = web.AppRunner(edge, access_log=None, handler_cancellation=True,
                           auto_decompress=False, shutdown_timeout=2)
    await runner.setup()
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    try:
        async with serve_app(relay.app, port=args.control_port):
            await web.TCPSite(runner, str(edge_ip), args.edge_port).start()
            print(f"Operator API on 127.0.0.1:{args.control_port}; worker-only ingress on {edge_ip}:{args.edge_port}", flush=True)
            await stop.wait()
    finally:
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--control-port", type=int, default=8765)
    parser.add_argument("--edge-port", type=int, required=True)
    parser.add_argument("--edge-ip", required=True)
    parser.add_argument("--edge-peer", required=True)
    asyncio.run(deploy(parser.parse_args()))


if __name__ == "__main__":
    main()
