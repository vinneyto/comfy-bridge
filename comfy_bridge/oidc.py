"""Owner-only native OAuth authorization and Authentik token checks."""

import asyncio
import base64
import hashlib
import hmac
import re
import secrets
import time
import webbrowser
from dataclasses import dataclass, field
from urllib.parse import urlencode

import aiohttp
import jwt
from aiohttp import web

from .common import BridgeError, bounded, object_json

RELAY = "https://comfy.camerapath.dev"
IDP = "https://auth.camerapath.dev/application/o/"
ISSUER = IDP + "comfy-bridge/"
CLIENT_ID = "comfy-bridge-native"
CALLBACK_PORT = 8766
CALLBACK = f"http://127.0.0.1:{CALLBACK_PORT}/callback"
SCOPES = frozenset({"openid", "comfy_bridge_worker"})
SESSION_SCOPES = SCOPES | {"offline_access"}
LOGIN_MAX_AGE = 60
MAX_TTL = 1800
SESSION_MAX_AGE = 12 * 60 * 60
RENEW_EARLY = 60
ENDPOINTS = {"authorization_endpoint": IDP + "authorize/", "token_endpoint": IDP + "token/",
             "userinfo_endpoint": IDP + "userinfo/", "jwks_uri": ISSUER + "jwks/"}
TOKEN_SHAPE = re.compile(r"[A-Za-z0-9._~-]{1,4096}")
KEY_ID = re.compile(r"[A-Za-z0-9._~-]{1,128}")


@dataclass(frozen=True)
class WorkerGrant:
    access: str = field(repr=False)
    refresh: str = field(repr=False)
    subject: str = field(repr=False)
    session_id: str = field(repr=False)
    expires: int
    deadline: int

    @property
    def renew_at(self):
        return min(self.expires - RENEW_EARLY, self.deadline)


def session_deadline(claims):
    started = claims.get("auth_time")
    sid = claims.get("sid")
    if (type(started) is not int or not 0 < started <= claims["iat"]
            or not isinstance(sid, str) or not TOKEN_SHAPE.fullmatch(sid)):
        raise BridgeError("Authentik did not bind the token to a login session")
    return started + SESSION_MAX_AGE


def worker_expiry(claims):
    if set(claims["scope"].split()) == SESSION_SCOPES:
        return min(claims["exp"], session_deadline(claims))
    return claims["exp"]  # Older CLI: a single access token, no renewal.


def same_text(a, b):
    return isinstance(a, str) and isinstance(b, str) and hmac.compare_digest(a.encode(), b.encode())


async def fetch_json(http, method, url, *, data=None, headers=None):
    try:
        async with http.request(method, url, data=data, headers=headers,
                                allow_redirects=False, timeout=aiohttp.ClientTimeout(total=5)) as res:
            if res.status != 200:
                raise BridgeError(f"Authentik returned HTTP {res.status}")
            return object_json(await bounded(res.content, 64 << 10))
    except (aiohttp.ClientError, TimeoutError):
        raise BridgeError("Authentik is not reachable") from None


class OIDC:
    def __init__(self, http, issuer, client_id, endpoints):
        self.http, self.issuer, self.client_id, self.endpoints = http, issuer, client_id, endpoints
        self.keys = {}
        self.loaded = float("-inf")
        self.key_lock = asyncio.Lock()

    @classmethod
    async def discover(cls, http):
        data = await fetch_json(http, "GET", ISSUER + ".well-known/openid-configuration")
        if data.get("issuer") != ISSUER or any(data.get(k) != v for k, v in ENDPOINTS.items()):
            raise BridgeError("unexpected Authentik issuer or endpoints")
        checks = (("S256", "code_challenge_methods_supported"), ("RS256", "id_token_signing_alg_values_supported"),
                  ("code", "response_types_supported"), ("refresh_token", "grant_types_supported"),
                  *((s, "scopes_supported") for s in SESSION_SCOPES))
        if any(not isinstance(data.get(field), list) or value not in data[field] for value, field in checks):
            raise BridgeError("Authentik does not advertise the required native flow")
        return cls(http, ISSUER, CLIENT_ID, ENDPOINTS)

    async def key_for(self, kid):
        async with self.key_lock:
            age = time.monotonic() - self.loaded
            if age >= 300 or (kid not in self.keys and age >= 30):
                self.loaded = time.monotonic()
                document = await fetch_json(self.http, "GET", self.endpoints["jwks_uri"])
                rows = document.get("keys")
                if not isinstance(rows, list) or len(rows) > 16:
                    raise BridgeError("invalid Authentik JWKS")
                parsed = {}
                for value in rows:
                    if (not isinstance(value, dict) or value.get("kty") != "RSA"
                            or value.get("use", "sig") != "sig" or value.get("alg", "RS256") != "RS256"
                            or not isinstance(value.get("kid"), str) or not KEY_ID.fullmatch(value["kid"])):
                        continue
                    try:
                        key = jwt.PyJWK.from_dict(value, algorithm="RS256").key
                        if key.key_size < 2048 or value["kid"] in parsed:
                            raise BridgeError("ambiguous or undersized Authentik signing key")
                        parsed[value["kid"]] = key
                    except (jwt.PyJWTError, ValueError, TypeError):
                        raise BridgeError("invalid Authentik signing key") from None
                self.keys = parsed
            if kid not in self.keys:
                raise BridgeError("unknown Authentik signing key")
            return self.keys[kid]

    async def verify(self, token, *, nonce=None):
        if not isinstance(token, str) or not TOKEN_SHAPE.fullmatch(token):
            raise BridgeError("invalid Authentik token")
        try:
            header = jwt.get_unverified_header(token)
            kid = header.get("kid")
            if header.get("alg") != "RS256" or not isinstance(kid, str) or not KEY_ID.fullmatch(kid):
                raise BridgeError("invalid Authentik signing header")
            key = await self.key_for(kid)
            claims = jwt.decode(token, key, algorithms=["RS256"], audience=self.client_id, issuer=self.issuer,
                                options={"require": ["iss", "aud", "sub", "iat", "exp"], "strict_aud": True})
        except (jwt.PyJWTError, ValueError, TypeError, RecursionError, OverflowError):
            raise BridgeError("invalid or expired Authentik token") from None
        iat, exp = claims["iat"], claims["exp"]
        if type(exp) is not int or type(iat) is not int or not 1 <= exp - iat <= MAX_TTL:
            raise BridgeError("invalid Authentik token lifetime")
        if not claims["sub"] or len(claims["sub"]) > 128:
            raise BridgeError("invalid Authentik subject")
        if nonce is not None and not same_text(claims.get("nonce"), nonce):
            raise BridgeError("Authentik returned the wrong nonce")
        return claims

    async def verify_access(self, token, owner=None, nonce=None, check_live=False):
        claims = await self.verify(token, nonce=nonce)
        scope = claims.get("scope")
        # Authentik's signed access tokens have azp/uid/scope; its ID tokens do not.
        if (claims.get("azp") != self.client_id or not isinstance(claims.get("uid"), str)
                or not claims["uid"] or not isinstance(scope, str) or set(scope.split()) not in (SCOPES, SESSION_SCOPES)
                or "act" in claims or (owner is not None and not same_text(claims["sub"], owner))):
            raise BridgeError("token is not approved for a Comfy Bridge worker")
        if worker_expiry(claims) <= time.time():
            raise BridgeError("Comfy Bridge sign-in expired")
        if check_live:
            account = await fetch_json(self.http, "GET", self.endpoints["userinfo_endpoint"],
                                       headers={"Authorization": "Bearer " + token})
            if not same_text(account.get("sub"), claims["sub"]):
                raise BridgeError("Authentik denied this worker identity")
        return claims

    async def grant(self, fields, nonce=None, previous=None):
        payload = await fetch_json(self.http, "POST", self.endpoints["token_endpoint"], data=fields)
        if str(payload.get("token_type", "")).lower() != "bearer":
            raise BridgeError("Authentik did not return a bearer token")
        identity = await self.verify(payload.get("id_token"), nonce=nonce)
        access = payload.get("access_token")
        claims = await self.verify_access(access, owner=identity["sub"], nonce=nonce)
        refresh = payload.get("refresh_token")
        if (set(claims["scope"].split()) != SESSION_SCOPES or not isinstance(refresh, str)
                or not TOKEN_SHAPE.fullmatch(refresh) or same_text(refresh, access)):
            raise BridgeError("Authentik did not issue a rotating refresh token")
        deadline = session_deadline(claims)
        if previous is not None and (
            not same_text(claims["sub"], previous.subject) or not same_text(claims["sid"], previous.session_id)
            or deadline != previous.deadline or claims["exp"] <= previous.expires
            or same_text(refresh, previous.refresh)
        ):
            raise BridgeError("Authentik changed the session or did not rotate the token")
        return WorkerGrant(access, refresh, claims["sub"], claims["sid"], claims["exp"], deadline)

    async def redeem(self, code, verifier, nonce, redirect_uri=CALLBACK):
        fields = {"grant_type": "authorization_code", "client_id": self.client_id, "redirect_uri": redirect_uri,
                  "code": code, "code_verifier": verifier}
        return await self.grant(fields, nonce=nonce)

    async def renew(self, previous):
        if time.time() >= previous.deadline:
            raise BridgeError("Comfy Bridge sign-in reached its 12-hour limit")
        return await self.grant({"grant_type": "refresh_token", "client_id": self.client_id,
                                 "refresh_token": previous.refresh}, previous=previous)


CALLBACK_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
                    "X-Content-Type-Options": "nosniff"}


async def browser_login(oidc, *, opener=None, port=CALLBACK_PORT, timeout=180):
    verifier, nonce, state = (secrets.token_urlsafe(48) for _ in range(3))
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    finished = asyncio.get_running_loop().create_future()

    async def callback(request):
        if request.host != f"127.0.0.1:{port}" or finished.done():
            raise web.HTTPBadRequest(headers=CALLBACK_HEADERS)
        q = request.query
        if len(q.getall("state", [])) != 1 or not same_text(q["state"], state):
            raise web.HTTPBadRequest(headers=CALLBACK_HEADERS)
        if q.get("error") and "code" not in q:
            finished.set_result(None)
            return web.Response(text="Authentik did not authorize this sign-in. Return to the terminal.",
                                status=403, headers=CALLBACK_HEADERS)
        if len(q.getall("code", [])) != 1 or not TOKEN_SHAPE.fullmatch(q["code"]):
            raise web.HTTPBadRequest(headers=CALLBACK_HEADERS)
        finished.set_result(q["code"])
        return web.Response(text="Sign-in received. Return to the Comfy Bridge terminal.", headers=CALLBACK_HEADERS)

    app = web.Application(client_max_size=4096)
    app.router.add_get("/callback", callback, allow_head=False)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=2, auto_decompress=False)
    await runner.setup()
    try:
        try:
            await web.TCPSite(runner, "127.0.0.1", port).start()
        except OSError:
            raise BridgeError(f"cannot open sign-in callback on 127.0.0.1:{port}; close any other worker") from None
        url = oidc.endpoints["authorization_endpoint"] + "?" + urlencode({
            "client_id": oidc.client_id, "redirect_uri": redirect_uri, "response_type": "code",
            "scope": " ".join(sorted(SESSION_SCOPES)), "state": state, "nonce": nonce,
            "code_challenge": challenge, "code_challenge_method": "S256", "max_age": str(LOGIN_MAX_AGE),
        })
        print("Opening Authentik sign-in in your browser…", flush=True)
        open_url = opener or webbrowser.open
        try:
            async with asyncio.timeout(timeout):
                opened = await asyncio.to_thread(open_url, url)
                if not opened:
                    # Contains only the request's public parameters, no code, tokens or verifier.
                    print(f"Open this URL in the browser on this Mac:\n{url}", flush=True)
                code = await finished
        except TimeoutError:
            raise BridgeError("browser sign-in timed out") from None
    finally:
        await runner.cleanup()
    if code is None:
        raise BridgeError("Authentik did not authorize this sign-in")
    return await oidc.redeem(code, verifier, nonce, redirect_uri)
