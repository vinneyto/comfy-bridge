package main

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/coder/websocket"
)

const (
	relayCommandTimeout = 30 * time.Second
	relayPingInterval   = 15 * time.Second
	relayPingTimeout    = 5 * time.Second
	relayMaxRequests    = 4
)

type relay struct {
	operator, worker string
	requests         chan struct{}
	mu               sync.Mutex
	peer             *relayPeer
}

type relayPeer struct {
	requests chan relayRequest
	done     chan struct{}
}

type relayRequest struct {
	ctx   context.Context
	body  []byte
	reply chan relayReply
}

type relayReply struct {
	code int
	body []byte
}

func newRelay(operator, worker string) http.Handler {
	if !tokenRE.MatchString(operator) || !tokenRE.MatchString(worker) ||
		subtle.ConstantTimeCompare([]byte(operator), []byte(worker)) == 1 {
		return http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			relayError(w, http.StatusServiceUnavailable, "relay not configured")
		})
	}
	return &relay{operator: operator, worker: worker, requests: make(chan struct{}, relayMaxRequests)}
}

func (s *relay) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.IsAbs() || r.URL.RawQuery != "" || r.URL.ForceQuery {
		relayError(w, http.StatusNotFound, "not found")
		return
	}
	var method, token string
	var handle http.HandlerFunc
	switch r.URL.EscapedPath() {
	case "/v1/commands":
		method, token, handle = http.MethodPost, s.operator, s.command
	case "/v1/worker":
		method, token, handle = http.MethodGet, s.worker, s.connectWorker
	default:
		relayError(w, http.StatusNotFound, "not found")
		return
	}
	if r.Method != method {
		w.Header().Set("Allow", method)
		relayError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if !relayOriginOK(r) {
		relayError(w, http.StatusForbidden, "origin not allowed")
		return
	}
	auth := r.Header.Values("Authorization")
	const bearer = "Bearer "
	if len(auth) != 1 || len(auth[0]) < len(bearer) || !strings.EqualFold(auth[0][:len(bearer)], bearer) ||
		subtle.ConstantTimeCompare([]byte(auth[0][len(bearer):]), []byte(token)) != 1 {
		w.Header().Set("WWW-Authenticate", "Bearer")
		relayError(w, http.StatusUnauthorized, "unauthorized")
		return
	}
	handle(w, r)
}

func relayOriginOK(r *http.Request) bool {
	origins := r.Header.Values("Origin")
	if len(origins) == 0 {
		return true // Native CLI clients have no Origin header.
	}
	if len(origins) != 1 || strings.ContainsAny(origins[0], "?#") {
		return false
	}
	u, err := url.Parse(origins[0])
	scheme := "http"
	if r.TLS != nil {
		scheme = "https"
	}
	return err == nil && u.Scheme == scheme && u.User == nil && u.Path == "" &&
		u.Host != "" && strings.EqualFold(u.Host, r.Host)
}

func relayWriteJSON(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

func relayError(w http.ResponseWriter, status int, message string) {
	body, _ := json.Marshal(result{Error: message})
	relayWriteJSON(w, status, body)
}

func (s *relay) command(w http.ResponseWriter, r *http.Request) {
	select {
	case s.requests <- struct{}{}:
		defer func() { <-s.requests }()
	default:
		relayError(w, http.StatusTooManyRequests, "relay busy")
		return
	}

	if r.ContentLength > maxCommand {
		relayError(w, http.StatusRequestEntityTooLarge, "command too large")
		return
	}
	body, err := bounded(r.Body, maxCommand)
	if len(body) > maxCommand {
		relayError(w, http.StatusRequestEntityTooLarge, "command too large")
		return
	}
	var cmd *command
	if err != nil || decodeOne(body, &cmd) != nil || cmd == nil || cmd.Op == "" {
		relayError(w, http.StatusBadRequest, "invalid command")
		return
	}

	s.mu.Lock()
	peer := s.peer
	s.mu.Unlock()
	if peer == nil {
		relayError(w, http.StatusServiceUnavailable, "worker unavailable")
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), relayCommandTimeout)
	defer cancel()
	req := relayRequest{ctx: ctx, body: body, reply: make(chan relayReply, 1)}
	select {
	case <-ctx.Done():
		relayError(w, http.StatusGatewayTimeout, "command not sent in time")
		return
	case <-peer.done:
		relayError(w, http.StatusServiceUnavailable, "worker unavailable")
		return
	case peer.requests <- req:
	}
	// Once handed off, wait for the worker loop to resolve the exchange. It
	// retires a failed connection before answering and never retries the command.
	reply := <-req.reply
	switch reply.code {
	case http.StatusOK:
		relayWriteJSON(w, reply.code, reply.body)
	case http.StatusServiceUnavailable:
		relayError(w, reply.code, "worker unavailable")
	case http.StatusGatewayTimeout:
		relayError(w, reply.code, "worker exchange timed out")
	default:
		relayError(w, http.StatusBadGateway, "worker exchange failed")
	}
}

// detach closes exactly the requested peer's slot, never a new connection.
func (s *relay) detach(peer *relayPeer) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.peer == peer {
		s.peer = nil
		close(peer.done)
	}
}

func (s *relay) connectWorker(w http.ResponseWriter, r *http.Request) {
	peer := &relayPeer{requests: make(chan relayRequest), done: make(chan struct{})}
	s.mu.Lock()
	busy := s.peer != nil
	if !busy {
		s.peer = peer
	}
	s.mu.Unlock()
	if busy {
		relayError(w, http.StatusConflict, "worker already connected")
		return
	}
	conn, err := websocket.Accept(&relayHandshakeWriter{ResponseWriter: w}, r, nil)
	if err != nil {
		s.detach(peer)
		return // Accept has already replied to the HTTP request.
	}
	defer conn.CloseNow()
	defer s.detach(peer)
	conn.SetReadLimit(maxReply)

	// Keep reading while idle to observe disconnects and handle pong frames.
	replies := make(chan []byte)
	go relayReadReplies(conn, peer.done, replies)
	ping := time.NewTicker(relayPingInterval)
	defer ping.Stop()
	for {
		select {
		case <-replies:
			return // Disconnect, malformed reply, or unsolicited reply.
		case <-ping.C:
			ctx, cancel := context.WithTimeout(context.Background(), relayPingTimeout)
			err := conn.Ping(ctx)
			cancel()
			if err != nil {
				return
			}
		case req := <-peer.requests:
			if req.ctx.Err() != nil {
				req.reply <- relayReply{code: http.StatusGatewayTimeout}
				continue // Nothing was written, so leave this peer connected.
			}
			// If the reader observed an unsolicited reply or failure while we
			// were idle, don't write a command to this peer.
			select {
			case <-replies:
				s.detach(peer)
				req.reply <- relayReply{code: http.StatusServiceUnavailable}
				return
			default:
			}
			reply := relayExchange(conn, req, replies)
			if reply.code != http.StatusOK {
				s.detach(peer)
				req.reply <- reply
				return
			}
			req.reply <- reply
		}
	}
}

func relayReadReplies(conn *websocket.Conn, done <-chan struct{}, replies chan<- []byte) {
	defer close(replies)
	for {
		typ, body, err := conn.Read(context.Background())
		var reply *result
		if err != nil || typ != websocket.MessageText || decodeOne(body, &reply) != nil || reply == nil {
			return
		}
		select {
		case <-done:
			return
		case replies <- body:
		}
	}
}

func relayExchange(conn *websocket.Conn, req relayRequest, replies <-chan []byte) relayReply {
	if conn.Write(req.ctx, websocket.MessageText, req.body) == nil {
		select {
		case body, ok := <-replies:
			if ok && req.ctx.Err() == nil {
				return relayReply{code: http.StatusOK, body: body}
			}
		case <-req.ctx.Done():
		}
	}
	if req.ctx.Err() != nil {
		return relayReply{code: http.StatusGatewayTimeout}
	}
	return relayReply{code: http.StatusBadGateway}
}

// Preserve the upgrade and hijack, but never reflect library diagnostics (which
// can contain raw request headers) back to clients.
type relayHandshakeWriter struct {
	http.ResponseWriter
	rejected bool
}

func (w *relayHandshakeWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *relayHandshakeWriter) WriteHeader(code int) {
	if w.rejected {
		return
	}
	if code >= 400 {
		w.rejected = true
		relayError(w.ResponseWriter, code, "WebSocket upgrade rejected")
		return
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *relayHandshakeWriter) Write(b []byte) (int, error) {
	if w.rejected {
		return len(b), nil
	}
	return w.ResponseWriter.Write(b)
}
