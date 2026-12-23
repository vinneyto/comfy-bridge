import asyncio
import ipaddress
import json
import ssl
import tempfile
import time
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from aiohttp import Fingerprint, WSMsgType, WSServerHandshakeError, web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from jwt.algorithms import RSAAlgorithm

from comfy_bridge.__main__ import serve_app
from comfy_bridge.common import BridgeError, session
from comfy_bridge.oidc import OIDC, SESSION_MAX_AGE, SESSION_SCOPES, worker_expiry
from comfy_bridge.relay import Relay


# Disposable IdP and relay credentials; no requests leave loopback.
CLIENT = "comfy-bridge-fixture"
OWNER = "a" * 64
OTHER_SUBJECT = "b" * 64
UID = "fixture-account-id"
NONCE = "fixture-browser-nonce"
KEY_ID = "fixture-rs256"
OPERATOR_TOKEN = "c" * 64
STATIC_WORKER_TOKEN = "d" * 64
IO_TIMEOUT = 5


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def tls_fixture(key):
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "loopback fixture")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(minutes=5))
            .add_extension(x509.SubjectAlternativeName([
                x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            ]), critical=False).sign(key, hashes.SHA256()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    with tempfile.TemporaryDirectory() as directory:
        pem = Path(directory) / "fixture.pem"
        pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ))
        context.load_cert_chain(pem)
    return context, Fingerprint(cert.fingerprint(hashes.SHA256()))


@asynccontextmanager
async def serve_tls(app, ssl_context):
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True, shutdown_timeout=2)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ssl_context).start()
        _, port = runner.addresses[0]
        yield f"https://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


class OIDCRelayTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.signing_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        public_jwk = RSAAlgorithm.to_jwk(cls.signing_key.public_key(), as_dict=True)
        cls.jwk = {field: public_jwk[field] for field in ("kty", "n", "e")} | {
            "kid": KEY_ID, "alg": "RS256", "use": "sig",
        }
        cls.tls, cls.fingerprint = tls_fixture(cls.signing_key)

    async def asyncSetUp(self):
        self.userinfo_calls = []
        self.userinfo_sub = OWNER
        self.revoked = set()
        self.jwks_requests = 0
        idp = web.Application()
        idp.router.add_get("/jwks", self.jwks)
        idp.router.add_get("/userinfo", self.userinfo)
        issuer = self.issuer = await self.enterAsyncContext(serve_app(idp))
        self.http = await self.enterAsyncContext(session())
        self.oidc = OIDC(self.http, issuer, CLIENT, {
            "authorization_endpoint": issuer + "/authorize",
            "token_endpoint": issuer + "/token",
            "userinfo_endpoint": issuer + "/userinfo",
            "jwks_uri": issuer + "/jwks",
        })
        relay = Relay(OPERATOR_TOKEN, None, worker_auth=self.authenticate_worker, timeout=IO_TIMEOUT)
        self.base = await self.enterAsyncContext(serve_tls(relay.app, self.tls))
        self.worker_url = self.base.replace("https://", "wss://", 1) + "/v1/worker"

    async def jwks(self, _request):
        self.jwks_requests += 1
        return web.json_response({"keys": [self.jwk]})

    async def userinfo(self, request):
        header = request.headers.get("Authorization")
        self.userinfo_calls.append(header)
        if not header or not header.startswith("Bearer ") or header[7:] in self.revoked:
            raise web.HTTPUnauthorized()
        return web.json_response({"sub": self.userinfo_sub, "uid": UID})

    async def authenticate_worker(self, token):
        try:
            claims = await self.oidc.verify_access(token, owner=OWNER, check_live=True)
        except BridgeError:
            raise web.HTTPUnauthorized() from None
        return worker_expiry(claims)

    def claims(self, **overrides):
        now = int(time.time())
        return {
            "iss": self.issuer, "aud": CLIENT, "sub": OWNER, "iat": now - 1,
            "exp": now + 60, "azp": CLIENT, "uid": UID,
            "scope": "openid comfy_bridge_worker", "nonce": NONCE,
        } | overrides

    def signed(self, claims, algorithm="RS256"):
        return jwt.encode(claims, self.signing_key, algorithm=algorithm, headers={"kid": KEY_ID})

    def connect(self, token):
        return self.http.ws_connect(self.worker_url, headers=bearer(token), ssl=self.fingerprint)

    async def assert_rejected(self, token):
        async with asyncio.timeout(IO_TIMEOUT):
            with self.assertRaises(WSServerHandshakeError) as rejected:
                async with self.connect(token):
                    self.fail("worker upgraded with rejected credentials")
        self.assertEqual(rejected.exception.status, 401)

    async def command(self, token, payload):
        async with self.http.post(self.base + "/v1/commands", headers=bearer(token),
                                  json=payload, ssl=self.fingerprint) as response:
            return response.status, await response.text()

    async def test_signed_access_claims_and_nonce(self):
        claims = self.claims()
        token = self.signed(claims)
        async with asyncio.timeout(IO_TIMEOUT):
            verified = await self.oidc.verify_access(token, owner=OWNER, nonce=NONCE)
            for name, value in claims.items():
                self.assertEqual(verified[name], value, name)
            with self.assertRaises(BridgeError):
                await self.oidc.verify_access(token, owner=OWNER, nonce="different nonce")
        self.assertGreater(self.jwks_requests, 0)
        self.assertEqual(self.userinfo_calls, [])

    async def test_worker_upgrade_rejects_wrong_claims_and_static_credentials(self):
        id_token = self.claims()
        now = int(time.time())
        for name in ("azp", "uid", "scope"):
            del id_token[name]
        cases = {
            "algorithm": self.signed(self.claims(), "RS384"),
            "issuer": self.signed(self.claims(iss=self.issuer + "/other")),
            "audience": self.signed(self.claims(aud="other-client")),
            "subject": self.signed(self.claims(sub=OTHER_SUBJECT)),
            "authorized party": self.signed(self.claims(azp="other-client")),
            "UID": self.signed(self.claims(uid="")),
            "scope": self.signed(self.claims(scope="openid comfy_bridge_worker_other")),
            "expiry": self.signed(self.claims(iat=now - 120, exp=now - 60)),
            "12h cutoff even with valid access expiry": self.signed(self.claims(
                auth_time=now - SESSION_MAX_AGE, sid="short-session", scope=" ".join(SESSION_SCOPES))),
            "ID token": self.signed(id_token),
            "former static token": STATIC_WORKER_TOKEN,
            "operator token": OPERATOR_TOKEN,
        }
        for reason, token in cases.items():
            with self.subTest(reason=reason):
                await self.assert_rejected(token)
        self.assertEqual(self.userinfo_calls, [], "reject invalid JWTs before calling UserInfo")

    async def test_revoked_access_and_userinfo_subject_mismatch_reject_upgrade(self):
        token = self.signed(self.claims())
        self.revoked.add(token)
        await self.assert_rejected(token)
        self.revoked.clear()
        self.userinfo_sub = OTHER_SUBJECT
        await self.assert_rejected(token)
        self.assertEqual(self.userinfo_calls, [bearer(token)["Authorization"]] * 2)

    async def test_oidc_worker_and_static_operator_keep_separate_roles(self):
        token = self.signed(self.claims())
        async with asyncio.timeout(IO_TIMEOUT):
            async with self.connect(token) as worker:
                status, _ = await self.command(token, {"op": "ping"})
                self.assertEqual(status, 401)
                ping = asyncio.create_task(self.command(OPERATOR_TOKEN, {"op": "ping"}))
                try:
                    self.assertEqual(await worker.receive_json(), {"op": "ping"})
                    await worker.send_json({"state": "online"})
                    status, payload = await ping
                    self.assertEqual(status, 200, payload)
                    self.assertEqual(json.loads(payload), {"state": "online"})
                finally:
                    ping.cancel()
                    await asyncio.gather(ping, return_exceptions=True)
        self.assertEqual(self.userinfo_calls, [bearer(token)["Authorization"]])

    async def test_worker_socket_is_fenced_at_expiry_and_can_reconnect(self):
        loop = asyncio.get_running_loop()
        wall_now = time.time()
        exp = int(wall_now) + 3
        deadline = loop.time() + (exp - wall_now)
        short_lived = self.signed(self.claims(auth_time=exp - SESSION_MAX_AGE, sid="expiring-session",
                                             scope=" ".join(SESSION_SCOPES)))
        async with asyncio.timeout_at(deadline + 1.0):
            async with self.connect(short_lived) as worker:
                self.assertLess(loop.time(), deadline)
                pending = asyncio.create_task(self.command(OPERATOR_TOKEN, {"op": "ping"}))
                try:
                    self.assertEqual(await worker.receive_json(), {"op": "ping"})
                    # No reply: expiry must fence an in-flight command, not just idle sockets.
                    closed = await worker.receive()
                    self.assertEqual(closed.type, WSMsgType.CLOSE, closed)
                    self.assertGreaterEqual(loop.time(), deadline - 0.1)
                    status, payload = await pending
                    self.assertEqual(status, 502, payload)
                finally:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
        await self.assert_rejected(short_lived)
        async with asyncio.timeout(IO_TIMEOUT):
            status, payload = await self.command(OPERATOR_TOKEN, {"op": "ping"})
            self.assertEqual(status, 503, payload)
            fresh = self.signed(self.claims())
            async with self.connect(fresh) as worker:
                self.assertFalse(worker.closed)


if __name__ == "__main__":
    unittest.main()
