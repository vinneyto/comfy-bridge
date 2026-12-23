import asyncio
import base64
import hashlib
import socket
import time
import unittest
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen
from urllib.error import HTTPError

import jwt
from aiohttp import web
from cryptography.hazmat.primitives.asymmetric import rsa

from comfy_bridge.__main__ import serve_app
from comfy_bridge.common import BridgeError, session
from comfy_bridge.oidc import OIDC, SESSION_MAX_AGE, SESSION_SCOPES, browser_login, worker_expiry


class BrowserLoginTests(unittest.IsolatedAsyncioTestCase):
    async def test_loopback_state_pkce_nonce_and_token_exchange(self):
        rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        public_key = jwt.algorithms.RSAAlgorithm.to_jwk(rsa_key.public_key(), as_dict=True)
        callback_port = choose_working_port()
        seen = {}
        fixture = web.Application()
        auth_time = int(time.time()) - 10
        refresh_requests = []

        async def token(request):
            form = await request.post()
            self.assertEqual(form["client_id"], "native-cli")
            self.assertNotIn("client_secret", form)
            now = int(time.time())
            extra = {}
            if form["grant_type"] == "authorization_code":
                self.assertEqual(form["code"], "fixture-code")
                self.assertEqual(form["redirect_uri"], seen["redirect_uri"][0])
                pkce = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest())
                self.assertEqual(pkce.rstrip(b"=").decode(), seen["code_challenge"][0])
                extra["nonce"] = seen["nonce"][0]
                fresh = "fixture-refresh-1"
                ttl = 120
            else:
                self.assertEqual(form["grant_type"], "refresh_token")
                self.assertNotIn("code", form)
                refresh_requests.append(form["refresh_token"])
                fresh = "fixture-refresh-2"
                ttl = 180
                if form["refresh_token"] != "fixture-refresh-1":
                    return web.json_response({"error": "invalid_grant"}, status=400)
            claims = {"sub": "fixture-owner", "iss": issuer, "aud": "native-cli", "iat": now,
                      "exp": now + ttl, "sid": "fixture-browser-session", "auth_time": auth_time} | extra
            headers = {"kid": "fixture-key"}
            return web.json_response({"token_type": "Bearer", "refresh_token": fresh,
                "id_token": jwt.encode(claims, rsa_key, algorithm="RS256", headers=headers),
                "access_token": jwt.encode(claims | {"azp": "native-cli", "uid": "fixture",
                    "scope": " ".join(sorted(SESSION_SCOPES))}, rsa_key, algorithm="RS256", headers=headers)})

        async def jwks(_):
            return web.json_response({"keys": [public_key | {"kid": "fixture-key", "use": "sig", "alg": "RS256"}]})

        def open_browser(authorization_url):
            seen.update(parse_qs(urlsplit(authorization_url).query))
            self.assertEqual(seen["response_type"], ["code"])
            self.assertEqual(seen["code_challenge_method"], ["S256"])
            self.assertNotIn("prompt", seen)
            self.assertEqual(seen["max_age"], ["60"])
            self.assertEqual(set(seen["scope"][0].split()), SESSION_SCOPES)
            self.assertNotIn("code_verifier", seen)
            redirect = seen["redirect_uri"][0]
            self.assertEqual(redirect, f"http://127.0.0.1:{callback_port}/callback")
            with self.assertRaises(HTTPError) as rejected:
                urlopen(redirect + "?state=not-this-login&code=fixture-code", timeout=3)
            self.assertEqual(rejected.exception.code, 400)
            rejected.exception.close()
            query = urlencode({"state": seen["state"][0], "code": "fixture-code"})
            with urlopen(redirect + "?" + query, timeout=3) as page:
                self.assertEqual(page.headers["Cache-Control"], "no-store")
                self.assertNotIn(b"fixture-code", page.read())
            return True

        fixture.add_routes([web.post("/token", token), web.get("/jwks", jwks)])
        async with session() as http, serve_app(fixture) as base:
            issuer = base + "/issuer/"
            oidc = OIDC(http, issuer, "native-cli", {"authorization_endpoint": base + "/authorize",
                "token_endpoint": base + "/token", "jwks_uri": base + "/jwks"})
            grant = await asyncio.wait_for(browser_login(oidc, opener=open_browser, port=callback_port), 7)
            self.assertGreater(grant.expires, time.time())
            verified = await oidc.verify_access(grant.access, owner="fixture-owner", nonce=seen["nonce"][0])
            self.assertEqual(verified["sub"], "fixture-owner")
            renewed = await oidc.renew(grant)
            self.assertNotEqual(renewed.refresh, grant.refresh)
            self.assertGreater(renewed.expires, grant.expires)
            self.assertEqual(renewed.deadline, auth_time + SESSION_MAX_AGE)
            self.assertEqual(refresh_requests, [grant.refresh])
            with self.assertRaises(BridgeError):
                await oidc.renew(renewed)
            self.assertEqual(refresh_requests, [grant.refresh, renewed.refresh])
            self.assertEqual(worker_expiry(verified | {"exp": grant.deadline + 30}), grant.deadline)


def choose_working_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
