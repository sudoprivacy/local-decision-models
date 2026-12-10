package main

import (
	"context"
	"io"
	"net"
	"os"
	"os/exec"
	"testing"
	"time"
)

func TestStandbyExpiryDoesNotCloseAClaimedStreamOrReopenAnIdleOne(t *testing.T) {
	opened := make(chan *sshStream, 8)
	pool := &sshStandby{lifetime: 120 * time.Millisecond, open: func() (*sshStream, error) {
		client, peer := net.Pipe()
		conn := &sshStream{Conn: client, ended: make(chan struct{})}
		go func() {
			_, _ = io.Copy(peer, peer)
			peer.Close()
			close(conn.ended)
		}()
		opened <- conn
		return conn, nil
	}}
	pool.prime()
	first := <-opened
	// Wait for publication, not just completion of the pipe constructor.
	deadline := time.Now().Add(2 * time.Second)
	for {
		pool.mu.Lock()
		ready := pool.spare == first
		pool.mu.Unlock()
		if ready {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("standby was never published")
		}
		time.Sleep(time.Millisecond)
	}
	used, err := pool.dial(context.Background(), "tcp", "")
	if err != nil || used != first {
		t.Fatal("the warmed stream was not used")
	}
	defer used.Close()
	next := <-opened
	for range 5 {
		pool.prime()
	}
	select {
	case <-next.ended:
	case <-time.After(2 * time.Second):
		t.Fatal("unused standby was not closed")
	}
	if err := used.SetDeadline(time.Now().Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := used.Write([]byte("x")); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 1)
	if _, err := io.ReadFull(used, buf); err != nil || string(buf) != "x" {
		t.Fatalf("claimed stream failed after expiry: %q %v", buf, err)
	}
	select {
	case <-opened:
		t.Fatal("idle expiry or a repeated prime opened an extra stream")
	default:
	}
}

func TestStdioEchoHelper(t *testing.T) {
	if os.Getenv("OFFICE_TEST_STDIO") != "1" {
		return
	}
	_, _ = io.Copy(os.Stdout, os.Stdin)
	os.Exit(0)
}
func TestPrivateTransportDuplexAndShutdown(t *testing.T) {
	if _, err := officeSSH("-untrusted"); err == nil {
		t.Fatal("unexpected alias")
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestStdioEchoHelper$")
	cmd.Env = append(os.Environ(), "OFFICE_TEST_STDIO=1")
	conn, err := connectProcess(cmd)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if err = conn.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	for _, msg := range []string{"employee query", "second frame"} {
		if _, err = conn.Write([]byte(msg)); err != nil {
			t.Fatal(err)
		}
		b := make([]byte, len(msg))
		if _, err = io.ReadFull(conn, b); err != nil || string(b) != msg {
			t.Fatalf("stream %q: %v", b, err)
		}
	}
}
