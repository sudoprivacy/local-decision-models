//go:build windows

package main

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sync"
	"syscall"
	"time"
)

// Each HTTP connection gets a stream to the pinned, fixed office destination.
// HTTP keep-alive reuses streams; upgrades remain bidirectional.
func officeSSH(host string) (http.RoundTripper, error) {
	if !regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$`).MatchString(host) {
		return nil, fmt.Errorf("invalid enrolled SSH alias")
	}
	ssh := filepath.Join(os.Getenv("SystemRoot"), "System32", "OpenSSH", "ssh.exe")
	pool := &sshStandby{
		lifetime: 30 * time.Second,
		open: func() (*sshStream, error) {
			cmd := exec.Command(ssh, "-CT", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no",
				"-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-W", "127.0.0.1:28775", host)
			cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
			return connectProcess(cmd)
		},
	}
	pool.transport = &http.Transport{
		MaxIdleConnsPerHost: 6, MaxConnsPerHost: 16, IdleConnTimeout: 60 * time.Second, ResponseHeaderTimeout: 90 * time.Second,
		DialContext: pool.dial,
	}
	return pool, nil
}

// Keep at most one extra authenticated stream during browser activity. It carries
// no HTTP request until claimed, and idle expiry never schedules a replacement.
type sshStandby struct {
	mu        sync.Mutex
	open      func() (*sshStream, error)
	opening   bool
	spare     *sshStream
	lifetime  time.Duration
	transport *http.Transport
}

type sshStream struct {
	net.Conn
	ended chan struct{}
}

func (p *sshStandby) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := p.transport.RoundTrip(r)
	if err == nil {
		p.prime()
	}
	return resp, err
}

func (p *sshStandby) prime() {
	p.mu.Lock()
	if p.opening || p.spare != nil {
		p.mu.Unlock()
		return
	}
	p.opening = true
	p.mu.Unlock()
	go func() {
		conn, err := p.open()
		p.mu.Lock()
		p.opening = false
		if err == nil {
			p.spare = conn
		}
		p.mu.Unlock()
		if err != nil {
			return
		}
		timer := time.NewTimer(p.lifetime)
		defer timer.Stop()
		select {
		case <-conn.ended:
		case <-timer.C:
		}
		p.mu.Lock()
		if p.spare == conn {
			p.spare = nil
			conn.Close()
		}
		p.mu.Unlock()
	}()
}

func (p *sshStandby) dial(ctx context.Context, _, _ string) (net.Conn, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p.mu.Lock()
	conn := p.spare
	p.spare = nil
	p.mu.Unlock()
	if conn != nil {
		select {
		case <-conn.ended:
			conn.Close()
		default:
			p.prime()
			return conn, nil
		}
	}
	conn, err := p.open()
	if err != nil {
		return nil, err
	}
	p.prime()
	return conn, nil
}

func connectProcess(cmd *exec.Cmd) (*sshStream, error) {
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stdin.Close()
		return nil, err
	}
	if err = cmd.Start(); err != nil {
		stdin.Close()
		stdout.Close()
		return nil, err
	}
	client, wire := net.Pipe()
	go func() { _, _ = io.Copy(stdin, wire); stdin.Close(); _ = cmd.Process.Kill() }()
	conn := &sshStream{Conn: client, ended: make(chan struct{})}
	go func() {
		_, _ = io.Copy(wire, stdout)
		close(conn.ended)
		wire.Close()
		_ = cmd.Wait()
	}()
	return conn, nil
}
