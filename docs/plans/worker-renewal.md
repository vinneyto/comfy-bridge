# Comfy worker automatic renewal

**Goal:** Keep 30-minute Authentik access tokens and renew without browser action for at most 12 hours from sign-in. Keep the refresh token in process memory, rotate it at every use, and require a browser after the absolute cutoff or loss of the refresh grant.

1. Add Authentik `offline_access` for the existing native worker only. Preserve owner, S256, the callback, short access tokens and compatibility with old workers. Read back the narrow policy and refresh rotation.
2. Validate renewed access tokens and bind them to the initial subject, Authentik session ID and signed authentication time. Cap admission and WebSocket lifespan at `auth_time + 12h` on the relay as well as on the Mac. A failed or ambiguous refresh is not replayed.
3. Reconnect between commands, before the current access token expires. Preserve the same worker object, ComfyUI WebSocket monitor and job IDs; inference runs independently on Mac. Test real local OAuth and WebSocket exchanges, actual signed cutoffs, token rotation, and pending control replies.
4. Check locked source archive and deploy the reviewed relay release with rollback and existing WSS/private operator verification. Report actual Authentik, fixture, and owner-Mac results separately.
