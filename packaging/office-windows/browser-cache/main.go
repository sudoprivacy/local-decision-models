// Run a loopback-only office browser mirror for immutable, origin-verified assets.
// All API, navigation, streaming, and WebSocket traffic uses the existing office forward.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

const operatorAddress = "127.0.0.1:18778"
const officeForward = "http://127.0.0.1:18777"

var publicAsset = regexp.MustCompile(`^[A-Za-z0-9_.-]+\.[A-Za-z0-9_-]{8}\.(js|mjs|css)$`)

type asset struct {
	body []byte
	etag string
}

func verifiedAssets(dir, manifest string) (map[string]asset, error) {
	raw, err := os.ReadFile(manifest)
	if err != nil {
		return nil, err
	}
	hashes := map[string]string{}
	if err := json.Unmarshal(raw, &hashes); err != nil {
		return nil, err
	}
	if len(hashes) == 0 || len(hashes) > 1000 {
		return nil, fmt.Errorf("invalid asset manifest size")
	}
	assets := make(map[string]asset, len(hashes))
	total := 0
	for name, expected := range hashes {
		if !publicAsset.MatchString(name) {
			return nil, fmt.Errorf("invalid asset name")
		}
		path := filepath.Join(dir, name)
		info, err := os.Stat(path)
		if err != nil || !info.Mode().IsRegular() || info.Size() > 8<<20 {
			return nil, fmt.Errorf("invalid asset file: %s", name)
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		total += len(b)
		sum := sha256.Sum256(b)
		if total > 64<<20 || hex.EncodeToString(sum[:]) != expected {
			return nil, fmt.Errorf("asset verification failed: %s", name)
		}
		assets["/assets/"+name] = asset{body: b, etag: `"` + expected + `"`}
	}
	return assets, nil
}

func officeHandler(address string, upstream *url.URL, assets map[string]asset, transport http.RoundTripper) http.Handler {
	proxy := &httputil.ReverseProxy{
		Transport: transport,
		Rewrite:   func(p *httputil.ProxyRequest) { p.SetURL(upstream); p.Out.Host = p.In.Host },
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, _ error) {
			http.Error(w, "The office MossWork connection is unavailable.", http.StatusBadGateway)
		},
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Host != address || r.URL.IsAbs() || r.Method == http.MethodConnect ||
			(r.Header.Get("Origin") != "" && r.Header.Get("Origin") != "http://"+address) ||
			r.Header.Get("Sec-Fetch-Site") == "cross-site" {
			http.Error(w, "Use the local office browser address.", http.StatusForbidden)
			return
		}
		if entry, ok := assets[r.URL.EscapedPath()]; ok && r.URL.RawQuery == "" && !r.URL.ForceQuery &&
			r.Header.Get("Authorization") == "" && (r.Method == http.MethodGet || r.Method == http.MethodHead) {
			contentType := "text/javascript; charset=utf-8"
			if filepath.Ext(r.URL.Path) == ".css" {
				contentType = "text/css; charset=utf-8"
			}
			w.Header().Set("Content-Type", contentType)
			w.Header().Set("X-Content-Type-Options", "nosniff")
			w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
			w.Header().Set("ETag", entry.etag)
			http.ServeContent(w, r, strings.TrimPrefix(r.URL.Path, "/assets/"), time.Time{}, bytes.NewReader(entry.body))
			return
		}
		proxy.ServeHTTP(w, r)
	})
}

func main() {
	dir := flag.String("assets", "", "directory of stock dashboard assets")
	manifest := flag.String("manifest", "", "origin-verified asset manifest")
	host := flag.String("ssh-host", "", "use private SSH streams to the registered DGX instead of the existing web forward")
	canonical := flag.Bool("primary", false, "serve the usual employee address using private SSH")
	flag.Parse()
	assets, err := verifiedAssets(*dir, *manifest)
	if err != nil {
		log.Fatal(err)
	}
	upstream, err := url.Parse(officeForward)
	if err != nil {
		log.Fatal(err)
	}
	address := operatorAddress
	var transport http.RoundTripper
	if *host != "" {
		transport, err = officeSSH(*host)
		if err != nil {
			log.Fatal(err)
		}
	}
	if *canonical {
		if *host == "" {
			log.Fatal("the primary employee address requires the pinned SSH route")
		}
		address = "127.0.0.1:18777"
	}
	server := &http.Server{Addr: address, Handler: officeHandler(address, upstream, assets, transport), ReadHeaderTimeout: 15 * time.Second}
	listener, err := net.Listen("tcp", address)
	if err != nil {
		log.Fatal(err)
	}
	// Start a private stream only after owning the expected loopback listener.
	// No HTTP request or employee data is sent until the first connection uses it.
	if standby, ok := transport.(interface{ prime() }); ok {
		standby.prime()
	}
	log.Printf("Serving %d verified office assets on %s", len(assets), address)
	log.Fatal(server.Serve(listener))
}
