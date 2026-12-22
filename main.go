package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"golang.org/x/term"
)

const version = "0.1.0"

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "comfy-bridge:", err)
		os.Exit(1)
	}
}
func help() {
	fmt.Fprintln(os.Stderr, `comfy-bridge | local ComfyUI worker and relay
  worker [-relay https://comfy.camerapath.dev] [-comfy http://127.0.0.1:8188] [-token-file PATH]
  relay  [-listen 127.0.0.1:8765] -operator-token-file PATH -worker-token-file PATH
  init   -dir PRIVATE_DIRECTORY
  ctl    [-relay http://127.0.0.1:8765] -token-file PATH -op ping|submit|status|watch|cancel|asset
         submit: -graph API.json -editor EDITOR.json [-id UUID]
         status/watch/cancel/asset: -id UUID; asset: [-index 0] -out PATH
  version`)
}
func run(ctx context.Context, args []string) error {
	if len(args) == 0 || args[0] == "help" || args[0] == "--help" || args[0] == "-h" {
		help()
		return nil
	}
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	parse := func() error {
		e := fs.Parse(args[1:])
		if e == nil && fs.NArg() != 0 {
			e = errors.New("unexpected positional arguments")
		}
		return e
	}
	switch args[0] {
	case "version":
		fmt.Println(version)
		return nil
	case "init":
		dir := fs.String("dir", "", "new private directory for relay credentials")
		if e := parse(); e != nil {
			return e
		}
		if *dir == "" {
			return errors.New("-dir is required")
		}
		if e := os.Mkdir(*dir, 0700); e != nil {
			return e
		}
		for _, role := range []string{"operator", "worker"} {
			if e := writeNew(filepath.Join(*dir, role+".token"), []byte(newToken()+"\n")); e != nil {
				return e
			}
		}
		fmt.Println("Created operator.token and worker.token; keep the operator token on the relay host.")
		return nil
	case "relay":
		addr := fs.String("listen", "127.0.0.1:8765", "loopback listener")
		of := fs.String("operator-token-file", "", "operator token file")
		wf := fs.String("worker-token-file", "", "worker token file")
		if e := parse(); e != nil {
			return e
		}
		h, _, e := net.SplitHostPort(*addr)
		if e != nil || !loopback(h) {
			return errors.New("relay requires a loopback listen address")
		}
		if *of == "" || *wf == "" {
			return errors.New("both token files are required")
		}
		op, e := token(*of)
		if e != nil {
			return e
		}
		wk, e := token(*wf)
		if e != nil {
			return e
		}
		if op == wk {
			return errors.New("worker and operator tokens must be distinct")
		}
		s := &http.Server{Handler: newRelay(op, wk), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 20 * time.Second, WriteTimeout: 40 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 8192}
		l, e := net.Listen("tcp", *addr)
		if e != nil {
			return e
		}
		go func() { <-ctx.Done(); _ = s.Close() }()
		log.Printf("Relay listening at %s", l.Addr())
		e = s.Serve(l)
		if errors.Is(e, http.ErrServerClosed) {
			return nil
		}
		return e
	case "worker":
		relay := fs.String("relay", "https://comfy.camerapath.dev", "relay HTTPS origin")
		comfy := fs.String("comfy", "http://127.0.0.1:8188", "local ComfyUI origin")
		tf := fs.String("token-file", "", "read worker token instead of prompting")
		if e := parse(); e != nil {
			return e
		}
		base, e := endpoint(*comfy, true)
		if e != nil {
			return e
		}
		server, e := endpoint(*relay, false)
		if e != nil {
			return e
		}
		secret, e := token(*tf)
		if e != nil {
			return e
		}
		w := newWorker(base)
		probe, cancel := context.WithTimeout(ctx, 5*time.Second)
		code, _, e := w.request(probe, "GET", "/system_stats", nil, 1<<20)
		cancel()
		if e != nil || code != 200 {
			return errors.New("start ComfyUI locally first; /system_stats was not reachable")
		}
		return w.serve(ctx, server, secret)
	case "ctl":
		relay := fs.String("relay", "http://127.0.0.1:8765", "relay origin")
		tf := fs.String("token-file", "", "operator token file")
		op := fs.String("op", "ping", "operation")
		id := fs.String("id", "", "job UUID")
		graph := fs.String("graph", "", "API JSON file")
		editor := fs.String("editor", "", "editable workflow JSON file")
		index := fs.Int("index", 0, "asset index")
		out := fs.String("out", "", "new PNG path")
		if e := parse(); e != nil {
			return e
		}
		base, e := endpoint(*relay, false)
		if e != nil {
			return e
		}
		cmd := command{Op: *op, ID: *id, Asset: *index}
		switch cmd.Op {
		case "ping":
		case "submit":
			if cmd.ID == "" {
				cmd.ID = newID()
			}
			if !uuidRE.MatchString(cmd.ID) {
				return errors.New("invalid job UUID")
			}
			cmd.Graph, e = read(*graph, maxCommand)
			if e != nil {
				return e
			}
			cmd.Editor, e = read(*editor, maxCommand)
			if e != nil {
				return e
			}
			if _, e = graphForJob(cmd.Graph, cmd.ID); e != nil {
				return e
			}
			if !validEditor(cmd.Editor) {
				return errors.New("expected editable workflow JSON")
			}
			fmt.Fprintln(os.Stderr, "Job ID:", cmd.ID)
		case "status", "watch", "cancel", "asset":
			if !uuidRE.MatchString(cmd.ID) {
				return errors.New("valid -id is required")
			}
			if cmd.Op == "asset" && (*out == "" || *index < 0) {
				return errors.New("-out and a non-negative -index are required")
			}
		default:
			return errors.New("unknown operation")
		}
		secret, e := token(*tf)
		if e != nil {
			return e
		}
		if cmd.Op == "watch" {
			cmd.Op = "status"
		}
		hc := client()
		for {
			r, e := invoke(ctx, hc, base, secret, cmd)
			if e != nil {
				return e
			}
			if cmd.Op == "asset" && r.Error == "" {
				if len(r.Data) == 0 || len(r.Data) > maxAsset {
					return errors.New("invalid asset response")
				}
				if e = writeNew(*out, r.Data); e != nil {
					return e
				}
			}
			r.Data = nil
			if e = json.NewEncoder(os.Stdout).Encode(r); e != nil {
				return e
			}
			if e = errorResult(r); e != nil {
				return e
			}
			if *op != "watch" || (r.State != "pending" && r.State != "in_progress") {
				return nil
			}
			if !pause(ctx, time.Second) {
				return ctx.Err()
			}
		}
	default:
		help()
		return errors.New("unknown subcommand")
	}
}
func token(path string) (string, error) {
	var b []byte
	var e error
	if path == "" {
		if !term.IsTerminal(int(os.Stdin.Fd())) {
			return "", errors.New("a TTY or -token-file is required")
		}
		fmt.Fprint(os.Stderr, "Access token: ")
		b, e = term.ReadPassword(int(os.Stdin.Fd()))
		fmt.Fprintln(os.Stderr)
	} else {
		b, e = read(path, 256)
	}
	if e != nil {
		return "", e
	}
	s := strings.TrimSpace(string(b))
	if !tokenRE.MatchString(s) {
		return "", errors.New("expected a 64-character access token")
	}
	return s, nil
}
func read(path string, n int64) ([]byte, error) {
	f, e := os.Open(path)
	if e != nil {
		return nil, e
	}
	defer f.Close()
	return bounded(f, n)
}
func writeNew(path string, b []byte) error {
	f, e := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if e != nil {
		return e
	}
	_, e = f.Write(b)
	return errors.Join(e, f.Close())
}
func invoke(ctx context.Context, hc *http.Client, base *url.URL, secret string, cmd command) (result, error) {
	var r result
	ctx, cancel := context.WithTimeout(ctx, 38*time.Second)
	defer cancel()
	b, e := json.Marshal(cmd)
	if e != nil || len(b) > maxCommand {
		return r, errors.New("invalid or oversized command")
	}
	req, e := http.NewRequestWithContext(ctx, "POST", route(base, "/v1/commands"), bytes.NewReader(b))
	if e != nil {
		return r, e
	}
	req.Header.Set("Authorization", "Bearer "+secret)
	req.Header.Set("Content-Type", "application/json")
	res, e := hc.Do(req)
	if e != nil {
		return r, errors.New("relay request failed; check job status before retrying a submission")
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		_, _ = io.Copy(io.Discard, io.LimitReader(res.Body, 4096))
		return r, fmt.Errorf("relay HTTP %d; check job status before retrying a submission", res.StatusCode)
	}
	b, e = bounded(res.Body, maxReply)
	if e != nil {
		return r, e
	}
	if e = decodeOne(b, &r); e != nil {
		return r, errors.New("invalid relay response")
	}
	if r.ID != cmd.ID && cmd.Op != "ping" && r.Error == "" {
		return r, errors.New("unexpected relay job ID")
	}
	return r, nil
}
