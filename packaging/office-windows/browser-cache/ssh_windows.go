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
	"syscall"
	"time"
)

// Each HTTP connection gets a stream to the pinned, fixed office destination.
// HTTP keep-alive reuses streams; upgrades remain bidirectional.
func officeSSH(host string) (*http.Transport, error) {
	if !regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$`).MatchString(host) {
		return nil, fmt.Errorf("invalid enrolled SSH alias")
	}
	ssh := filepath.Join(os.Getenv("SystemRoot"), "System32", "OpenSSH", "ssh.exe")
	return &http.Transport{
		MaxIdleConnsPerHost: 6, MaxConnsPerHost: 16, IdleConnTimeout: 60 * time.Second, ResponseHeaderTimeout: 90 * time.Second,
		DialContext: func(ctx context.Context, network, address string) (net.Conn, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			cmd := exec.Command(ssh, "-CT", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no",
				"-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-W", "127.0.0.1:28775", host)
			cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
			return connectProcess(cmd)
		},
	}, nil
}

func connectProcess(cmd *exec.Cmd) (net.Conn, error) {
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
	go func() { _, _ = io.Copy(wire, stdout); wire.Close(); _ = cmd.Wait() }()
	return client, nil
}
