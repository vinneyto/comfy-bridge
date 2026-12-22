package main

import (
	"bytes"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"
)

const maxCommand = 12 << 20
const maxAsset = 12 << 20
const maxReply = 17 << 20

type command struct {
	Op     string          `json:"op"`
	ID     string          `json:"id,omitempty"`
	Graph  json.RawMessage `json:"graph,omitempty"`
	Editor json.RawMessage `json:"editor,omitempty"`
	Asset  int             `json:"asset,omitempty"`
}
type result struct {
	ID              string    `json:"id,omitempty"`
	State           string    `json:"state,omitempty"`
	Workflow        string    `json:"workflow,omitempty"`
	Progress        *progress `json:"progress,omitempty"`
	Assets          []string  `json:"assets,omitempty"`
	CancelRequested bool      `json:"cancel_requested,omitempty"`
	Error           string    `json:"error,omitempty"`
	Data            []byte    `json:"data,omitempty"`
}
type progress struct {
	Node  string `json:"node"`
	Value int    `json:"value"`
	Max   int    `json:"max"`
}

type node struct {
	Class  string                     `json:"class_type"`
	Inputs map[string]json.RawMessage `json:"inputs"`
}

var uuidRE = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
var idRE = regexp.MustCompile(`^[0-9]+(:[0-9]+)*$`)
var tokenRE = regexp.MustCompile(`^[0-9a-f]{64}$`)
var inputImageRE = regexp.MustCompile(`^data:image/(jpeg|png);base64,[A-Za-z0-9+/]+={0,2}$`)
var modelRE = regexp.MustCompile(`^[A-Za-z0-9_.-]+\.safetensors$`)
var assetRE = regexp.MustCompile(`^image_[0-9]+_[0-9]+_\.png$`)
var numericLimits = map[string]int{"width": 2048, "height": 2048, "batch_size": 1, "steps": 40, "resolution.megapixels": 2}

func newID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = (b[6] & 15) | 64
	b[8] = (b[8] & 63) | 128
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
}
func newToken() string { var b [32]byte; _, _ = rand.Read(b[:]); return hex.EncodeToString(b[:]) }
func bounded(r io.Reader, n int64) ([]byte, error) {
	b, e := io.ReadAll(io.LimitReader(r, n+1))
	if e == nil && int64(len(b)) > n {
		e = errors.New("body exceeds limit")
	}
	return b, e
}
func graphForJob(raw json.RawMessage, id string) (map[string]node, error) {
	var ns map[string]node
	if !uuidRE.MatchString(id) || json.Unmarshal(raw, &ns) != nil || len(ns) == 0 || len(ns) > 256 {
		return nil, errors.New("expected a bounded ComfyUI API graph")
	}
	saves := 0
	for k, n := range ns {
		if !idRE.MatchString(k) || n.Inputs == nil {
			return nil, errors.New("invalid node ID or inputs")
		}
		for field, max := range numericLimits {
			if raw, ok := n.Inputs[field]; ok {
				var value float64
				if json.Unmarshal(raw, &value) != nil || value <= 0 || value > float64(max) {
					return nil, errors.New("dimension, sampling, or batch input exceeds the worker limit")
				}
			}
		}
		switch n.Class {
		case "LoadImageBase64Nak":
			var data string
			if len(n.Inputs) != 1 || json.Unmarshal(n.Inputs["data"], &data) != nil || !inputImageRE.MatchString(data) {
				return nil, errors.New("only embedded JPEG/PNG inputs are permitted")
			}
			header, encoded, _ := strings.Cut(data, ",")
			pix, e := base64.StdEncoding.Strict().DecodeString(encoded)
			if e != nil {
				return nil, errors.New("invalid embedded image")
			}
			cfg, kind, e := image.DecodeConfig(bytes.NewReader(pix))
			if e != nil || header != "data:image/"+kind+";base64" || cfg.Width < 1 || cfg.Height < 1 || cfg.Width > 4096 || cfg.Height > 4096 || cfg.Width*cfg.Height > 12_000_000 {
				return nil, errors.New("embedded image is invalid or too large")
			}
		case "UNETLoader", "CLIPLoader", "VAELoader":
			field := map[string]string{"UNETLoader": "unet_name", "CLIPLoader": "clip_name", "VAELoader": "vae_name"}[n.Class]
			var name string
			if json.Unmarshal(n.Inputs[field], &name) != nil || !modelRE.MatchString(name) {
				return nil, errors.New("model must be a local safetensors basename")
			}
		case "CLIPTextEncode", "ConditioningZeroOut", "ReferenceMultiLatent", "PrimitiveStringMultiline", "EmptyFlux2LatentImage", "KSampler", "VAEDecode", "ImageCrop", "ImageScale", "SolidMask", "FeatherMask", "ImageCompositeMasked", "EmptyImage":
			// Explicit owner-reviewed class set, not any class submitted by the relay.
		case "SaveImage":
			saves++
			n.Inputs["filename_prefix"], _ = json.Marshal("remote/" + id + "/image_" + strings.ReplaceAll(k, ":", "0"))
		default:
			return nil, errors.New("graph contains a node outside the worker allowlist")
		}
	}
	if saves != 1 {
		return nil, errors.New("MVP supports exactly one SaveImage output")
	}
	return ns, nil
}
func validEditor(raw json.RawMessage) bool {
	var d struct {
		Nodes []json.RawMessage `json:"nodes"`
		Links []json.RawMessage `json:"links"`
	}
	return json.Unmarshal(raw, &d) == nil && len(d.Nodes) > 0 && d.Links != nil
}
func loopback(host string) bool { ip := net.ParseIP(host); return ip != nil && ip.IsLoopback() }
func endpoint(s string, localOnly bool) (*url.URL, error) {
	u, e := url.Parse(s)
	if e != nil || u.Hostname() == "" || u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || (u.Path != "" && u.Path != "/") || u.RawPath != "" || (u.Scheme != "https" && !(u.Scheme == "http" && loopback(u.Hostname()))) || (localOnly && !loopback(u.Hostname())) {
		return nil, errors.New("use an HTTPS origin, or an explicit loopback HTTP address")
	}
	return u, nil
}
func route(base *url.URL, path string) string { return base.Scheme + "://" + base.Host + path }
func wsRoute(base *url.URL, path string) string {
	s := base.Scheme
	if s == "https" {
		s = "wss"
	} else {
		s = "ws"
	}
	return s + "://" + base.Host + path
}
func client() *http.Client {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.Proxy = nil
	return &http.Client{Transport: t, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
}
func decodeOne(b []byte, v any) error {
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if e := d.Decode(v); e != nil {
		return e
	}
	if e := d.Decode(new(any)); e != io.EOF {
		return errors.New("expected exactly one JSON value")
	}
	return nil
}
