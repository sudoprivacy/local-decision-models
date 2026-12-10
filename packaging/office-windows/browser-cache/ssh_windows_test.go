package main

import (
	"io"
	"os"
	"os/exec"
	"testing"
	"time"
)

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
