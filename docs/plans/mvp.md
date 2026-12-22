# Comfy Bridge Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Deliver an offline-verifiable Go relay and an Apple Silicon CLI for the owner's local ComfyUI.

**Architecture:** An outbound WebSocket carries strictly typed job operations from a loopback-only relay. The worker talks only to loopback ComfyUI. Operator and worker have separate tokens; no public publication in this stage.

**Tech Stack:** Go, `net/http`, `coder/websocket`, `x/term`, ComfyUI v0.48.0 API.

## Tasks

1. `protocol.go` + `protocol_test.go`: define the wire contract and fail-closed graph/asset restrictions. Run `go test ./...` and exercise rejection and safe output naming.
2. `relay.go`, `worker.go`: implement separate role authentication, reconnect, scoped submission/status/cancel, editor save and PNG download. Use server and client limits, exact job IDs and no blind submit retry.
3. `integration_test.go`: exercise a Go fixture behind actual HTTP and WebSockets: submit, editor readback, progress, terminal success, safe asset output, job-scoped cancel, auth rejection and reconnect without replay. Run `go test -race ./...`.
4. `main.go`, `README.md`: commands and local operating instructions. Run `go vet ./...`, compile the ARM64 Mac binary, exercise the Linux CLI, and keep source in a local Git commit. Do not publish DNS/proxy/service.
