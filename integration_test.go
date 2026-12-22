package main

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
)

func TestRelayWorkerLifecycle(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 12*time.Second)
	defer cancel()
	var mu sync.Mutex
	saved := map[string][]byte{}
	state := map[string]string{}
	submissions := 0
	cancels := 0
	downloads := 0
	localProgress := make(chan string, 8)
	makePNG := image.NewRGBA(image.Rect(0, 0, 2, 2))
	makePNG.Set(0, 0, color.RGBA{255, 0, 0, 255})
	var output bytes.Buffer
	_ = png.Encode(&output, makePNG)
	compliant := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		respond := func(v any) { _ = json.NewEncoder(w).Encode(v) }
		if r.URL.Path == "/ws" {
			c, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			defer c.CloseNow()
			cc := c.CloseRead(ctx)
			for {
				select {
				case <-cc.Done():
					return
				case id := <-localProgress:
					err = wsjson.Write(cc, c, map[string]any{"type": "progress", "data": map[string]any{"prompt_id": id, "node": "1", "value": 3, "max": 16}})
					if err != nil {
						return
					}
				}
			}
		}
		mu.Lock()
		defer mu.Unlock()
		path := r.URL.Path
		switch {
		case path == "/system_stats":
			respond(map[string]any{})
		case strings.HasPrefix(path, "/userdata/workflows/Remote/"):
			if r.Method == "POST" && r.URL.Query().Get("overwrite") == "false" {
				if _, ok := saved[path]; ok {
					w.WriteHeader(409)
					return
				}
				saved[path], _ = io.ReadAll(r.Body)
				respond(path)
				return
			}
			if b, ok := saved[path]; r.Method == "GET" && ok {
				_, _ = w.Write(b)
				return
			}
			w.WriteHeader(404)
		case path == "/prompt" && r.Method == "POST":
			var req struct {
				ID     string          `json:"prompt_id"`
				Prompt map[string]node `json:"prompt"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if !uuidRE.MatchString(req.ID) || saved["/userdata/workflows/Remote/"+req.ID+".json"] == nil || string(req.Prompt["2"].Inputs["filename_prefix"]) != `"remote/`+req.ID+`/image_2"` {
				w.WriteHeader(400)
				return
			}
			submissions++
			state[req.ID] = "in_progress"
			localProgress <- req.ID
			respond(map[string]string{"prompt_id": req.ID})
		case strings.HasPrefix(path, "/api/jobs/"):
			id, tail, _ := strings.Cut(strings.TrimPrefix(path, "/api/jobs/"), "/")
			if tail == "cancel" && r.Method == "POST" {
				cancels++
				state[id] = "cancelled"
				respond(map[string]bool{"cancelled": true})
				return
			}
			if state[id] == "" {
				w.WriteHeader(404)
				return
			}
			respond(map[string]string{"id": id, "status": state[id]})
		case strings.HasPrefix(path, "/history/"):
			id := strings.TrimPrefix(path, "/history/")
			a := []outputImage{{"image_2_00001_.png", "remote/" + id, "output"}, {"image_2_00002_.png", "other-folder", "output"}}
			respond(map[string]any{id: map[string]any{"outputs": map[string]any{"2": map[string]any{"images": a}}}})
		case path == "/view":
			folder := r.URL.Query().Get("subfolder")
			id := strings.TrimPrefix(folder, "remote/")
			if folder == id || state[id] != "completed" || r.URL.Query().Get("type") != "output" || r.URL.Query().Get("filename") != "image_2_00001_.png" {
				w.WriteHeader(403)
				return
			}
			downloads++
			_, _ = w.Write(output.Bytes())
		default:
			t.Errorf("unexpected upstream route: %s %s", r.Method, path)
			w.WriteHeader(404)
		}
	}))
	defer compliant.Close()
	op, workerToken := newToken(), newToken()
	relay := newRelay(op, workerToken)
	hs := httptest.NewUnstartedServer(relay)
	workerConnections := make(chan net.Conn, 4)
	hs.Config.ConnState = func(c net.Conn, state http.ConnState) {
		if state == http.StateHijacked {
			workerConnections <- c
		}
	}
	hs.Start()
	defer hs.Close()
	relayURL, _ := endpoint(hs.URL, false)
	localURL, _ := endpoint(compliant.URL, true)
	wc, wcancel := context.WithCancel(ctx)
	worker := newWorker(localURL)
	stopped := make(chan error, 1)
	go func() { stopped <- worker.serve(wc, relayURL, workerToken) }()
	t.Cleanup(func() {
		wcancel()
		select {
		case <-stopped:
		case <-time.After(4 * time.Second):
			t.Error("worker did not stop")
		}
	})
	hc := client()
	if _, err := invoke(ctx, hc, relayURL, workerToken, command{Op: "ping"}); err == nil {
		t.Fatal("worker token authorized operator")
	}
	waitFor := func(fn func() bool) {
		t.Helper()
		for ctx.Err() == nil {
			if fn() {
				return
			}
			time.Sleep(20 * time.Millisecond)
		}
		t.Fatal("condition timed out")
	}
	cmd := func(c command) result {
		t.Helper()
		v, e := invoke(ctx, hc, relayURL, op, c)
		if e != nil {
			t.Fatal(e)
		}
		return v
	}
	waitFor(func() bool {
		r, e := invoke(ctx, hc, relayURL, op, command{Op: "ping"})
		return e == nil && r.State == "online"
	})
	graph := json.RawMessage(`{"1":{"class_type":"EmptyImage","inputs":{"width":64,"height":64,"batch_size":1}}, "2":{"class_type":"SaveImage","inputs":{"images":["1",0]}}}`)
	editor := json.RawMessage(`{"nodes":[{"id":1}],"links":[]}`)
	id := newID()
	first := command{Op: "submit", ID: id, Graph: graph, Editor: editor}
	if v := cmd(first); v.Error != "" || v.State != "pending" {
		t.Fatalf("submit: %+v", v)
	}
	waitFor(func() bool {
		v := cmd(command{Op: "status", ID: id})
		return v.State == "in_progress" && v.Progress != nil && v.Progress.Value == 3
	})
	if v := cmd(first); v.Error == "" {
		t.Fatal("duplicate submit allowed")
	}
	firstSocket := <-workerConnections
	if err := firstSocket.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case <-workerConnections:
	case <-ctx.Done():
		t.Fatal("worker did not reconnect")
	}
	waitFor(func() bool {
		v, e := invoke(ctx, hc, relayURL, op, command{Op: "status", ID: id})
		return e == nil && v.State == "in_progress"
	})
	if v := cmd(first); v.Error == "" {
		t.Fatal("duplicate submit allowed after reconnect")
	}
	mu.Lock()
	state[id] = "completed"
	mu.Unlock()
	if v := cmd(command{Op: "status", ID: id}); v.State != "completed" || len(v.Assets) != 1 {
		t.Fatalf("status: %+v", v)
	}
	if v := cmd(command{Op: "asset", ID: id}); v.Error != "" || !bytes.Equal(v.Data, output.Bytes()) {
		t.Fatalf("asset: %+v", v)
	}
	if v := cmd(command{Op: "asset", ID: id, Asset: 1}); v.Error == "" {
		t.Fatal("allowed unrelated asset")
	}
	id2 := newID()
	first.ID = id2
	if v := cmd(first); v.Error != "" {
		t.Fatalf("second submit: %+v", v)
	}
	if v := cmd(command{Op: "cancel", ID: id2}); !v.CancelRequested || v.State != "cancelled" {
		t.Fatalf("cancel: %+v", v)
	}
	if v := cmd(command{Op: "cancel", ID: newID()}); v.Error == "" {
		t.Fatal("cancelled unowned job")
	}
	mu.Lock()
	defer mu.Unlock()
	if submissions != 2 || cancels != 1 || downloads != 1 || state[id] != "completed" {
		t.Fatalf("unexpected calls: submits=%d cancels=%d downloads=%d", submissions, cancels, downloads)
	}
}
