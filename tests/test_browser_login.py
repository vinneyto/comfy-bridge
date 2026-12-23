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
from comfy_bridge.common import session
from comfy_bridge.oidc import OIDC, SCOPES, browser_login


class BrowserLoginTests(unittest.IsolatedAsyncioTestCase):
    async def test_loopback_state_pkce_nonce_and_token_exchange(self):
        rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        public_key = jwt.algorithms.RSAAlgorithm.to_jwk(rsa_key.public_key(), as_dict=True)
        callback_port = choose_working_port()
        seen = {}
        fixture = web.Application()

        async def token(request):
            form = await request.post()
            self.assertEqual(form["code"], "fixture-code")
            self.assertEqual(form["grant_type"], "authorization_code")
            self.assertEqual(form["redirect_uri"], seen["redirect_uri"][0])
            self.assertEqual(form["client_id"], "native-cli")
            self.assertNotIn("client_secret", form)
            pkce = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest())
            self.assertEqual(pkce.rstrip(b"=").decode(), seen["code_challenge"][0])
            now = int(time.time())
            claims = {"sub": "fixture-owner", "iss": issuer, "aud": "native-cli", "iat": now,
                      "exp": now + 60, "nonce": seen["nonce"][0]}
            headers = {"kid": "fixture-key"}
            return web.json_response({"token_type": "Bearer",
                "id_token": jwt.encode(claims, rsa_key, algorithm="RS256", headers=headers),
                "access_token": jwt.encode(claims | {"azp": "native-cli", "uid": "fixture",
                    "scope": " ".join(sorted(SCOPES))}, rsa_key, algorithm="RS256", headers=headers)})

        async def jwks(_):
            return web.json_response({"keys": [public_key | {"kid": "fixture-key", "use": "sig", "alg": "RS256"}]})

        def open_browser(authorization_url):
            seen.update(parse_qs(urlsplit(authorization_url).query))
            self.assertEqual(seen["response_type"], ["code"])
            self.assertEqual(seen["code_challenge_method"], ["S256"])
            self.assertEqual(seen["prompt"], ["login"])
            self.assertEqual(seen["max_age"], ["0"])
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
            access, expires = await asyncio.wait_for(browser_login(oidc, opener=open_browser, port=callback_port), 7)
            self.assertGreater(expires, time.time())
            verified = await oidc.verify_access(access, owner="fixture-owner", nonce=seen["nonce"][0])
            self.assertEqual(verified["sub"], "fixture-owner")


def choose_working_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
