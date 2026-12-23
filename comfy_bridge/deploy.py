"""Run the private command API and a separate worker-only Caddy upstream."""

import argparse
import asyncio
import ipaddress
import signal
from pathlib import Path

from aiohttp import web

from .__main__ import access_token, serve_app
from .relay import Relay


async def deploy(args):
    relay = Relay(access_token(args.credentials / "operator.token"),
                  access_token(args.credentials / "worker.token"))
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
