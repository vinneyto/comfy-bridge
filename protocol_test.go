package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestGraphConfinement(t *testing.T) {
	id := newID()
	good := `{"1":{"class_type":"EmptyImage","inputs":{"width":64,"height":64,"batch_size":1}}, "2":{"class_type":"SaveImage","inputs":{"images":["1",0],"filename_prefix":"untrusted"}}}`
	ns, err := graphForJob(json.RawMessage(good), id)
	if err != nil || string(ns["2"].Inputs["filename_prefix"]) != `"remote/`+id+`/image_2"` {
		t.Fatalf("unexpected result %v", err)
	}
	for _, text := range []string{strings.Replace(good, "EmptyImage", "LoadImage", 1), strings.Replace(good, "EmptyImage", "LoadImageURLNak", 1), strings.Replace(good, "64", "32768", 1), strings.Replace(good, `"batch_size":1`, `"batch_size":64`, 1), `{"2":{"class_type":"UNETLoader","inputs":{"unet_name":"subdir/a.safetensors"}}}`, `{"1":{"class_type":"LoadImageBase64Nak","inputs":{"data":"data:image/jpeg;base64,abcd"}},"2":{"class_type":"SaveImage","inputs":{}}}`, `{"nodes":[],"links":[]}`} {
		if _, e := graphForJob(json.RawMessage(text), id); e == nil {
			t.Fatalf("unexpectedly accepted %s", text)
		}
	}
	for _, u := range []string{"http://example.org", "http://localhost:8188", "https://127.0.0.1:8188/extra", "http://127.0.0.1:?", "http://127.0.0.1:8188/?redirect=x"} {
		if _, e := endpoint(u, false); e == nil {
			t.Fatalf("accepted %s", u)
		}
	}
	if _, e := endpoint("https://example.org", true); e == nil {
		t.Fatal("accepted remote ComfyUI")
	}
}
