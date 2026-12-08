"""Install the DGX end of the office's private, web-only OpenSSH forward."""

import argparse
import base64
import hashlib
import ipaddress
import os
import pwd
import struct
import subprocess
import tempfile
from pathlib import Path


USER = "mosswork-web-relay"
PORT = 28775
DROPIN = Path("/etc/ssh/sshd_config.d/68-mosswork-office-web.conf")
KEYS = Path("/etc/ssh/mosswork-office-web.pub")
SSHD = "/usr/sbin/sshd"
KEEPALIVES = "    ClientAliveInterval 15\n    ClientAliveCountMax 3\n"


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        os.fchmod(stream.fileno(), 0o644)
    os.replace(stream.name, path)


def effective(user, source):
    return subprocess.check_output([SSHD, "-T", "-C", f"user={user},addr={source},host=office"], text=True)


def install(public_key, fingerprint, office_address):
    if os.geteuid() != 0:
        raise SystemExit("Run through the DGX administrator's sudo.")
    address = ipaddress.IPv4Address(office_address)
    fields = public_key.split()
    if len(fields) < 2 or fields[0] != "ssh-ed25519":
        raise ValueError("Expected the office web client's Ed25519 public key")
    raw = base64.b64decode(fields[1], validate=True)
    if len(raw) != 51 or not raw.startswith(struct.pack(">I", 11) + b"ssh-ed25519" + struct.pack(">I", 32)):
        raise ValueError("Invalid public key")
    if "SHA256:" + base64.b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=") != fingerprint:
        raise ValueError("The key differs from the office console fingerprint")
    key = f'from="{address}",restrict,port-forwarding,permitlisten="127.0.0.1:{PORT}" ssh-ed25519 {fields[1]}\n'
    config = f"""# MossWork office browser relay
Match User {USER}
    AuthorizedKeysFile {KEYS}
    AuthenticationMethods publickey
    PasswordAuthentication no
    KbdInteractiveAuthentication no
    AllowTcpForwarding remote
    AllowStreamLocalForwarding no
    GatewayPorts no
{KEEPALIVES}    PermitListen 127.0.0.1:{PORT}
    PermitOpen none
    MaxSessions 0
    PermitTTY no
    PermitTunnel no
    AllowAgentForwarding no
    X11Forwarding no
Match all
"""
    desired = {DROPIN: config.encode(), KEYS: key.encode()}
    previous = {}
    for path, contents in desired.items():
        if path.is_symlink():
            raise ValueError(f"Review existing configuration before changing {path}")
        previous[path] = path.read_bytes() if path.exists() else None
        if previous[path] not in (None, contents):
            if path != DROPIN or previous[path] != config.replace(KEEPALIVES, "").encode():
                raise ValueError(f"Review existing configuration before changing {path}")
    try:
        account = pwd.getpwnam(USER)
    except KeyError:
        account = None
    if account and (account.pw_shell != "/usr/sbin/nologin" or not all(p.exists() for p in desired)):
        raise ValueError("Existing account is outside this deployment")
    admin = os.environ.get("SUDO_USER") or "root"
    original = effective(admin, address)
    changed = []
    added_account = False
    try:
        for path, contents in desired.items():
            if previous[path] != contents:
                save(path, contents)
                changed.append(path)
        if not account:
            subprocess.run(["useradd", "--system", "--user-group", "--no-create-home",
                            "--home-dir", "/nonexistent", "--shell", "/usr/sbin/nologin", USER], check=True)
            added_account = True
        subprocess.run([SSHD, "-t"], check=True)
        settings = set(effective(USER, address).splitlines())
        required = {"allowtcpforwarding remote", "allowstreamlocalforwarding no", "permitopen none",
                    f"permitlisten 127.0.0.1:{PORT}", "gatewayports no", "maxsessions 0",
                    "clientaliveinterval 15", "clientalivecountmax 3",
                    "authenticationmethods publickey", f"authorizedkeysfile {KEYS}"}
        if required - settings or effective(admin, address) != original:
            raise ValueError(f"Unexpected effective SSH configuration: {sorted(required - settings)}")
        subprocess.run(["systemctl", "reload", "ssh"], check=True)
    except BaseException:
        for path in reversed(changed):
            if previous[path] is None:
                path.unlink()
            else:
                save(path, previous[path])
        if added_account:
            subprocess.run(["userdel", USER], check=True)
        subprocess.run([SSHD, "-t"], check=True)
        subprocess.run(["systemctl", "reload", "ssh"], check=True)
        raise
    print(f"Configured {USER} for DGX loopback port {PORT}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-key", required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--office-address", required=True)
    options = parser.parse_args()
    install(options.public_key, options.fingerprint, options.office_address)
