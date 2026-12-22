package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"log"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
)

type worker struct {
	base     *url.URL
	http     *http.Client
	clientID string
	jobs     map[string]*job // accessed by only the command loop
	mu       sync.Mutex
	progress map[string]progress
}
type job struct {
	saveID, prefix, workflow string
	submitted, cancelled     bool
}
type outputImage struct {
	Filename  string `json:"filename"`
	Subfolder string `json:"subfolder"`
	Type      string `json:"type"`
}

func newWorker(base *url.URL) *worker {
	return &worker{base: base, http: client(), clientID: newID(), jobs: make(map[string]*job), progress: make(map[string]progress)}
}

func (w *worker) request(ctx context.Context, method, path string, body []byte, limit int64) (int, []byte, error) {
	req, err := http.NewRequestWithContext(ctx, method, route(w.base, path), bytes.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	res, err := w.http.Do(req)
	if err != nil {
		return 0, nil, errors.New("local ComfyUI request failed")
	}
	defer res.Body.Close()
	b, err := bounded(res.Body, limit)
	return res.StatusCode, b, err
}

func (w *worker) handle(ctx context.Context, c command) (r result) {
	r.ID = c.ID
	fail := func(message string) result { r.Error = message; return r }
	if c.Op == "ping" {
		r.ID = ""
		r.State = "online"
		return r
	}
	if !uuidRE.MatchString(c.ID) {
		return fail("invalid job ID")
	}
	j := w.jobs[c.ID]
	path := "/api/jobs/" + c.ID
	switch c.Op {
	case "submit":
		if j != nil {
			return fail("job ID already used; check status rather than resubmitting")
		}
		if len(w.jobs) >= 256 {
			return fail("worker job limit reached; restart only after active jobs finish")
		}
		ns, err := graphForJob(c.Graph, c.ID)
		if err != nil {
			return fail(err.Error())
		}
		if !validEditor(c.Editor) {
			return fail("expected editor JSON with nodes and links")
		}
		j = &job{workflow: "workflows/Remote/" + c.ID + ".json"}
		for id, n := range ns {
			if n.Class == "SaveImage" {
				j.saveID = id
				j.prefix = "image_" + strings.ReplaceAll(id, ":", "0") + "_"
				break
			}
		}
		w.jobs[c.ID] = j
		r.Workflow = j.workflow
		userPath := "/userdata/" + url.PathEscape(j.workflow)
		code, _, err := w.request(ctx, "POST", userPath+"?overwrite=false", c.Editor, 4096)
		if err != nil || code != 200 {
			return fail("could not save editor graph; no inference submitted")
		}
		code, stored, err := w.request(ctx, "GET", userPath, nil, maxCommand)
		if err != nil || code != 200 || !bytes.Equal(stored, c.Editor) {
			return fail("editor graph readback failed; no inference submitted")
		}
		payload, _ := json.Marshal(map[string]any{"prompt": ns, "client_id": w.clientID, "prompt_id": c.ID})
		// Retain this ID even if the POST result is lost. No command resubmits it.
		j.submitted = true
		code, b, err := w.request(ctx, "POST", "/prompt", payload, 2<<20)
		if code == 400 {
			j.submitted = false
			return fail("local ComfyUI rejected this graph; check its node/model validation")
		}
		var receipt struct {
			ID string `json:"prompt_id"`
		}
		if err != nil || code != 200 || json.Unmarshal(b, &receipt) != nil || receipt.ID != c.ID {
			return fail("submit outcome unconfirmed; query this job ID, do not resubmit")
		}
		r.State = "pending"
		return r
	case "status", "cancel", "asset":
		if j == nil || !j.submitted {
			return fail("unknown or unsubmitted job on this worker")
		}
		r.Workflow = j.workflow
	default:
		return fail("unsupported command")
	}
	if c.Op == "cancel" {
		code, b, err := w.request(ctx, "POST", path+"/cancel", nil, 1024)
		var reply struct {
			Cancelled *bool `json:"cancelled"`
		}
		if err != nil || code != 200 || json.Unmarshal(b, &reply) != nil || reply.Cancelled == nil {
			return fail("job-scoped cancel was unavailable or its result was unconfirmed; no global interrupt used")
		}
		r.CancelRequested = *reply.Cancelled
		j.cancelled = j.cancelled || r.CancelRequested
	}
	code, b, err := w.request(ctx, "GET", path, nil, maxReply)
	if err != nil {
		return fail("could not read local job state")
	}
	if code == 404 && c.Op != "asset" {
		if j.cancelled {
			r.State = "cancelled"
		} else {
			r.State = "unknown"
		}
		return r
	}
	var status struct {
		ID     string `json:"id"`
		Status string `json:"status"`
	}
	if code != 200 || json.Unmarshal(b, &status) != nil || status.ID != c.ID {
		return fail("invalid local job state")
	}
	switch status.Status {
	case "pending", "in_progress", "completed", "failed", "cancelled":
		r.State = status.Status
	default:
		return fail("unrecognized local job state")
	}
	if r.State == "in_progress" {
		w.mu.Lock()
		p, ok := w.progress[c.ID]
		w.mu.Unlock()
		if ok {
			r.Progress = &p
		}
	}
	if r.State != "completed" {
		if c.Op == "asset" {
			return fail("job has not successfully completed")
		}
		return r
	}
	// Only the assigned SaveImage node's files, never caller-provided paths.
	code, b, err = w.request(ctx, "GET", "/history/"+c.ID, nil, maxReply)
	var hist map[string]struct {
		Outputs map[string]struct {
			Images []outputImage `json:"images"`
		} `json:"outputs"`
	}
	if err != nil || code != 200 || json.Unmarshal(b, &hist) != nil {
		return fail("could not verify output history")
	}
	for _, a := range hist[c.ID].Outputs[j.saveID].Images {
		if a.Type == "output" && a.Subfolder == "remote/"+c.ID && strings.HasPrefix(a.Filename, j.prefix) && assetRE.MatchString(a.Filename) {
			r.Assets = append(r.Assets, a.Filename)
		}
	}
	if c.Op != "asset" {
		return r
	}
	if c.Asset < 0 || c.Asset >= len(r.Assets) {
		return fail("asset index is out of range")
	}
	q := url.Values{"filename": {r.Assets[c.Asset]}, "subfolder": {"remote/" + c.ID}, "type": {"output"}}
	code, b, err = w.request(ctx, "GET", "/view?"+q.Encode(), nil, maxAsset)
	if err != nil || code != 200 {
		return fail("could not download bounded PNG output")
	}
	r.Data, err = cleanPNG(b)
	if err != nil {
		return fail("output is invalid or too large")
	}
	return r
}

func cleanPNG(b []byte) ([]byte, error) {
	cfg, err := png.DecodeConfig(bytes.NewReader(b))
	if err != nil || cfg.Width < 1 || cfg.Height < 1 || cfg.Width > 4096 || cfg.Height > 4096 || cfg.Width*cfg.Height > 8_500_000 {
		return nil, errors.New("invalid PNG dimensions")
	}
	im, err := png.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	if err = png.Encode(&buf, im); err != nil || buf.Len() > maxAsset {
		return nil, errors.New("output PNG exceeds limit or failed to encode")
	}
	return buf.Bytes(), nil
}

func (w *worker) serve(ctx context.Context, relay *url.URL, token string) error {
	go w.monitor(ctx)
	for ctx.Err() == nil {
		headers := http.Header{"Authorization": {"Bearer " + token}}
		connect, cancel := context.WithTimeout(ctx, 10*time.Second)
		c, res, err := websocket.Dial(connect, wsRoute(relay, "/v1/worker"), &websocket.DialOptions{HTTPClient: w.http, HTTPHeader: headers})
		cancel()
		if err != nil && res != nil && (res.StatusCode == 401 || res.StatusCode == 403) {
			return errors.New("worker token was rejected")
		}
		if err == nil {
			log.Print("Connected; Ctrl-C disconnects the worker")
			w.exchange(ctx, c)
			_ = c.CloseNow()
		}
		if ctx.Err() == nil {
			log.Print("Relay unavailable; retry in 2 seconds")
		}
		if !pause(ctx, 2*time.Second) {
			break
		}
	}
	return nil
}
func (w *worker) exchange(ctx context.Context, c *websocket.Conn) {
	c.SetReadLimit(maxCommand)
	for {
		typ, b, err := c.Read(ctx)
		if err != nil {
			return
		}
		if typ != websocket.MessageText {
			return
		}
		var cmd command
		if decodeOne(b, &cmd) != nil {
			return
		}
		run, cancel := context.WithTimeout(ctx, 20*time.Second)
		r := w.handle(run, cmd)
		err = wsjson.Write(run, c, r)
		cancel()
		if err != nil {
			return
		}
	}
}
func (w *worker) monitor(ctx context.Context) {
	for ctx.Err() == nil {
		dial, cancel := context.WithTimeout(ctx, 5*time.Second)
		c, _, e := websocket.Dial(dial, wsRoute(w.base, "/ws?clientId="+w.clientID), &websocket.DialOptions{HTTPClient: w.http})
		cancel()
		if e == nil {
			w.watch(ctx, c)
			_ = c.CloseNow()
		}
		if !pause(ctx, 2*time.Second) {
			return
		}
	}
}
func (w *worker) watch(ctx context.Context, c *websocket.Conn) {
	c.SetReadLimit(8 << 20)
	for {
		typ, b, err := c.Read(ctx)
		if err != nil {
			return
		}
		if typ != websocket.MessageText {
			continue
		}
		var event struct {
			Type string `json:"type"`
			Data struct {
				progress
				ID string `json:"prompt_id"`
			} `json:"data"`
		}
		if json.Unmarshal(b, &event) != nil || event.Type != "progress" || !uuidRE.MatchString(event.Data.ID) || event.Data.Max <= 0 || event.Data.Value < 0 || event.Data.Value > event.Data.Max {
			continue
		}
		w.mu.Lock()
		if len(w.progress) >= 512 {
			clear(w.progress)
		}
		w.progress[event.Data.ID] = event.Data.progress
		w.mu.Unlock()
	}
}
func pause(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}
func errorResult(r result) error {
	if r.Error != "" {
		return fmt.Errorf("%s", r.Error)
	}
	return nil
}
