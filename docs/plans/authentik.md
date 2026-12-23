# Native Authentik login for Comfy Bridge

**Goal:** Replace public static worker authentication with owner-only OIDC Authorization Code + S256 PKCE. Keep local smoke and the private operator token unchanged.

1. Pin existing Authentik issuer, exact loopback callback and public client identifier. Use a distinct provider with one immutable subject and S256 policy. Verify permissions, lifetimes and grant allowlist before activation.
2. Add the CLI callback, OAuth exchange, nonce and signed-token verification. Relay checks issuer/audience/owner/scope/token class and closes the socket on expiration. Use a vetted JWT library and the existing TLS stack. No public login fallback or persisted credentials.
3. Run real loopback transport fixtures covering login, PKCE state, wrong roles, wrong claims, expiration and reconnect. Verify Authentik discovery and unauthorized behavior over HTTPS, then switch the existing service with rollback. Archive sources and lockfile, extract and rerun tests. Owner's live passkey login remains separate.
