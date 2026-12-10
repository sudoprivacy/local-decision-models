package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestVerifiedAssetsAndOriginRouting(t *testing.T) {
	const name = "index.abcd1234.js"
	const code = "stock-content"
	dir := t.TempDir()
	write := func(name string, data []byte) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	write(name, []byte(code))
	data, _ := json.Marshal(map[string]string{name: fmt.Sprintf("%x", sha256.Sum256([]byte(code)))})
	write("manifest.json", data)
	entries, err := verifiedAssets(dir, filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	write(name, []byte("other-content"))
	if _, err = verifiedAssets(dir, filepath.Join(dir, "manifest.json")); err == nil {
		t.Fatal("accepted mismatched bytes")
	}
	var calls atomic.Int32
	source := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Host != operatorAddress {
			t.Errorf("upstream host %q", r.Host)
		}
		if r.URL.Path == "/api/test" {
			b, _ := io.ReadAll(r.Body)
			if string(b) != "员工原话" || r.Header.Get("Authorization") != "Bearer fixture" {
				t.Error("request changed")
			}
		}
		fmt.Fprint(w, "office reply")
	}))
	defer source.Close()
	u, _ := url.Parse(source.URL)
	h := officeHandler(operatorAddress, u, entries, nil)
	send := func(method, path string, headers map[string]string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, path, strings.NewReader("员工原话"))
		r.Host = operatorAddress
		for k, v := range headers {
			r.Header.Set(k, v)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		return w
	}
	path := "/assets/" + name
	w := send("GET", path, nil)
	if w.Code != 200 || w.Body.String() != code || !strings.Contains(w.Header().Get("Content-Type"), "javascript") {
		t.Fatal(w)
	}
	w = send("GET", path, map[string]string{"Range": "bytes=0-4"})
	if w.Code != 206 || w.Body.String() != "stock" {
		t.Fatal(w)
	}
	w = send("GET", path, map[string]string{"If-None-Match": entries[path].etag})
	if w.Code != 304 {
		t.Fatal(w.Code)
	}
	for _, p := range []string{"/login", "/sw.js", "/assets/unknown.abcdefgh.css", path + "?v=next"} {
		if w := send("GET", p, nil); w.Body.String() != "office reply" {
			t.Fatal(p, w.Code)
		}
	}
	if w = send("POST", "/api/test", map[string]string{"Authorization": "Bearer fixture"}); w.Body.String() != "office reply" {
		t.Fatal(w.Code)
	}
	if w = send("GET", path, map[string]string{"Origin": "https://elsewhere.example"}); w.Code != 403 {
		t.Fatal(w.Code)
	}
	if calls.Load() != 5 {
		t.Fatalf("upstream requests %d", calls.Load())
	}
}

func TestUpgradeReachesOfficeWithoutReplayingApplicationData(t *testing.T) {
	const first, second = "client frame", "office reply"
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Upgrade") != "websocket" || r.URL.Path != "/api/chat/ws" {
			t.Error("invalid upgrade")
			return
		}
		conn, rw, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Error(err)
			return
		}
		defer conn.Close()
		conn.SetDeadline(time.Now().Add(5 * time.Second))
		fmt.Fprint(rw, "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n")
		rw.Flush()
		b := make([]byte, len(first))
		if _, err := io.ReadFull(rw, b); err != nil || string(b) != first {
			t.Error("client frame", err)
			return
		}
		fmt.Fprint(rw, second)
		rw.Flush()
	}))
	defer origin.Close()
	u, _ := url.Parse(origin.URL)
	browser := httptest.NewServer(officeHandler(operatorAddress, u, nil, nil))
	defer browser.Close()
	conn, err := net.Dial("tcp", browser.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	conn.SetDeadline(time.Now().Add(5 * time.Second))
	fmt.Fprintf(conn, "GET /api/chat/ws HTTP/1.1\r\nHost: %s\r\nOrigin: http://%s\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n", operatorAddress, operatorAddress)
	reader := bufio.NewReader(conn)
	reply, err := http.ReadResponse(reader, nil)
	if err != nil || reply.StatusCode != 101 {
		t.Fatal("upgrade failed", err)
	}
	fmt.Fprint(conn, first)
	b := make([]byte, len(second))
	if _, err = io.ReadFull(reader, b); err != nil || string(b) != second {
		t.Fatal("office frame", err)
	}
}
