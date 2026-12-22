# Comfy Bridge

Local prototype: a Go relay, an outbound Mac worker, and an operator CLI in one binary. The worker uses ComfyUI's loopback API; it does not forward the editor or execute shell commands. This stage does not publish `comfy.camerapath.dev` or install a background service.

## Run the private smoke test

Requires Go for building on the relay host and ComfyUI with the v0.48.0 job API on the Mac. The Apple Silicon release binary needs no Go installation.

On the relay host, from this repo:

```sh
go build -o ./comfy-bridge .
./comfy-bridge init -dir "$HOME/.comfy-bridge-test"
./comfy-bridge relay \
  -operator-token-file "$HOME/.comfy-bridge-test/operator.token" \
  -worker-token-file "$HOME/.comfy-bridge-test/worker.token"
```

Leave the operator token on the server. Transfer the worker token securely out of band (or fetch just that token file over your existing private SSH access; keep mode `0600`). Do not paste it into a chat. For the private test, forward the loopback relay port over SSH from the Mac:

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 deploy@YOUR_EXISTING_SSH_HOST
```

With the SSH session and your local ComfyUI already running, in another Mac terminal:

```sh
chmod +x ./comfy-bridge-darwin-arm64
./comfy-bridge-darwin-arm64 worker -relay http://127.0.0.1:8765
```

Enter the worker token at the hidden prompt (or pass `-token-file PATH`). Use `-comfy http://127.0.0.1:PORT` if needed. Stop the worker with Ctrl-C; that disconnects remote control but does not stop an already submitted ComfyUI job.

Operator commands on the relay host:

```sh
OP="$HOME/.comfy-bridge-test/operator.token"
./comfy-bridge ctl -token-file "$OP" -op ping
./comfy-bridge ctl -token-file "$OP" -op submit -graph examples/smoke-api.json -editor examples/smoke-editor.json
# Use the exact UUID printed by submit for the next commands:
./comfy-bridge ctl -token-file "$OP" -op watch -id JOB_UUID
./comfy-bridge ctl -token-file "$OP" -op asset -id JOB_UUID -out ./result.png
./comfy-bridge ctl -token-file "$OP" -op cancel -id RUNNING_JOB_UUID
```

ComfyUI saves the editor JSON under **Workflows → Remote → JOB_UUID.json**. It is the separately supplied editable export; the operator must supply matching API and editor graphs. The worker rewrites only the executable graph's `SaveImage` prefix to `remote/JOB_UUID/image_NODE`. The binary checks the saved editor bytes before submitting. `watch` polls status and reports the last sampling progress received over the local ComfyUI WebSocket. A successful download is restricted to that job's output and is re-encoded as PNG without prompt or workflow metadata. For a useful active-cancellation test, run a permitted graph that lasts long enough to cancel.

## Prototype limits

- One connected, trusted Mac and a single operator; separate independently generated tokens. No browser enrollment, keychain retention, launch daemon, or public reverse proxy in this version. Do not expose the loopback test port to the Internet. Future proxying should expose only `/v1/worker` to the Mac over WSS, with `/v1/commands` private to the relay host.
- At most one `SaveImage` node per submission. Supported nodes are a fixed local allowlist for the existing FLUX 3 samples and a cheap `EmptyImage` smoke test. Inputs must be embedded JPEG/PNG; no URL loaders, arbitrary file reads, model install, video, shell, or blanket queue interruption. Submit a single output branch when adapting a full studio graph.
- In-memory worker tracking survives a network reconnect, not a worker process restart. A lost submit acknowledgement does **not** justify resubmission; query the printed UUID. Only the exact job-specific cancel endpoint is used; there is no fallback to global `/interrupt`.
- Tests use Go HTTP/WebSocket fixtures, not a Mac GPU. The tiny smoke workflow is for the first real Mac check.
