"""Per-user entry point installed with the offline Windows office gateway MSI."""

import argparse
import ctypes
import hashlib
import hmac
import json
import msvcrt
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

import psutil

SCRIPTS = Path(__file__).resolve().parent
DATA = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels" / "OfficeGateway"
PORTS = {"status": 18774, "turn": 18770}
PYTHON = str(Path(sys.executable).with_name("python.exe"))


def store(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        json.dump(data, output)
    os.replace(output.name, path)


@contextmanager
def installation_lock():
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "install.lock").open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def lamp_configs(profile, doc):
    from ldm.site_approval import approval_active

    if doc["schema_version"] != 1:
        raise ValueError("Unsupported site profile version")
    base = {k: doc[k] for k in ("actor", "thread", "expires_at")}
    if not all(isinstance(base[k], str) and base[k] for k in ("actor", "thread")):
        raise ValueError("Missing MossWork account or thread binding")
    if "grant_lifetime" in doc:
        base.update(durable_binding(profile, doc))
    if not approval_active(base):
        raise ValueError("Site approval expired or revoked")
    ports = {**PORTS, **doc.get("ports", {})}
    if (
        set(ports) != set(PORTS)
        or len(set(ports.values())) != len(ports)
        or not all(type(port) is int and 0 < port <= 65535 for port in ports.values())
    ):
        raise ValueError("The two loopback ports must be distinct TCP ports")
    target = {k: doc["target"][k] for k in ("gateway_identity", "room_id", "node_id", "product_type")}
    if not target["gateway_identity"] or any(
        type(target[k]) is not int for k in ("room_id", "node_id", "product_type")
    ):
        raise ValueError("Invalid site target")

    def local_file(name):
        p = (profile.parent / name).resolve(strict=True)
        if not p.is_file():
            raise ValueError("Site profile must reference regular files")
        return str(p)

    status = {
        **base,
        **target,
        "port": ports["status"],
        "status_key_file": local_file(doc["status_key_file"]),
    }
    if len(Path(status["status_key_file"]).read_bytes().strip()) < 32:
        raise ValueError("Invalid status credential")
    if doc.get("interface"):
        status["interface"] = doc["interface"]
    if "read_nodes" in doc:
        nodes = doc["read_nodes"]
        if not isinstance(nodes, list) or not 1 <= len(nodes) <= 64:
            raise ValueError("Expected between one and 64 enrolled read targets")
        for node in nodes:
            if (
                not isinstance(node, dict)
                or set(node) != {"label", "node_id", "room_id", "product_type"}
                or not isinstance(node["label"], str)
                or not 1 <= len(node["label"].strip()) <= 50
                or not all(type(node[k]) is int for k in ("node_id", "room_id", "product_type"))
                or not 0 < node["node_id"] < 2**64
                or node["room_id"] < 0
                or node["product_type"] <= 0
            ):
                raise ValueError("Invalid individual read target")
        if any(len({n[k] for n in nodes}) != len(nodes) for k in ("label", "node_id")):
            raise ValueError("Read target labels and IDs must be unique")
        status["read_nodes"] = nodes
    configs = {"status": status}
    control = doc.get("control")
    if control is None:
        return configs
    policy_path = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels/single-lamp/policy.private.json"
    policy = json.loads(policy_path.read_bytes())
    if (
        any(policy.get(k) != target[k] for k in ("gateway_identity", "room_id", "node_id"))
        or policy.get("physical_target_confirmed") is not True
        or policy.get("manual_recovery_verified") is not True
    ):
        raise ValueError(
            "The installed single-lamp policy has not approved this target and its independent recovery"
        )
    owner = local_file(control["owner_token_file"])
    digest = hashlib.sha256(Path(owner).read_bytes().strip()).hexdigest()
    if not hmac.compare_digest(digest, policy["owner_token_sha256"]):
        raise ValueError("The single-lamp owner credential does not match the installed policy")
    archive = local_file(control["lamp_module_zip"])
    expected = control["lamp_module_sha256"]
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != expected:
        raise ValueError("Installed field CLI archive differs from the reviewed release")
    web = local_file(control["web_key_file"])
    model = local_file(control["model_key_file"])
    keys = [Path(p).read_bytes().strip() for p in (status["status_key_file"], web, model)]
    if min(map(len, keys)) < 32 or len(set(keys)) != 3:
        raise ValueError("Separate status, write and model credentials are required")
    if not isinstance(control["grant"], str) or not control["grant"]:
        raise ValueError("Missing grant ID")
    mode = control.get("grant_mode", "single")
    if mode not in ("single", "repeatable"):
        raise ValueError("Unsupported grant mode")
    configs["turn"] = {
        **base,
        "grant": control["grant"],
        **({"grant_mode": mode, "target": target} if mode != "single" else {}),
        "port": ports["turn"],
        "environment": "office",
        "ledger": str(DATA / "turns.sqlite"),
        "owner_token_file": owner,
        "model_origin": "http://127.0.0.1:18769",
        "web_key_file": web,
        "model_key_file": model,
        "lamp_cli": [PYTHON, "-B", str(SCRIPTS / "field_cli.py"), archive, expected],
        **({"interface": status["interface"]} if "interface" in status else {}),
    }
    if "web_score_key_file" in control:
        from provision_office_lamp_credentials import credential_paths, require_private_paths

        paths = credential_paths(doc, status, profile.parent)
        key_file = next(path for path in paths if path.name == control["web_score_key_file"])
        require_private_paths([profile.parent, key_file])
        key = key_file.read_bytes().strip()
        if len(key) < 32 or key in keys or key == Path(owner).read_bytes().strip():
            raise ValueError("The web model receipt requires its own credential")
        configs["turn"]["web_score_key_file"] = str(key_file)
    if control.get("additional_lamps") is not None:
        from enroll_office_lamp import extra_lamp_targets
        from provision_office_lamp_credentials import require_private_paths
        from site_field_process import NAMED_LAMP_RELEASE, SINGLE_LAMP_RELEASE

        if mode != "repeatable" or not configs["turn"].get("web_score_key_file"):
            raise ValueError("Named lamps require repeatable grants and a registered web scorer")
        targets = dict(extra_lamp_targets(status, control).values())
        if targets and expected == SINGLE_LAMP_RELEASE:
            # Existing single-lamp enrollments pin an executor predating --target.
            # Commissioning extra lamps stages the reviewed multi-lamp build alongside the profile.
            named_archive = profile.parent / f"commissioned-lamps-{NAMED_LAMP_RELEASE[:12]}.zip"
            require_private_paths([profile.parent, named_archive])
            if hashlib.sha256(named_archive.read_bytes()).hexdigest() != NAMED_LAMP_RELEASE:
                raise ValueError("The commissioned multi-lamp field executor differs from its reviewed release")
            configs["turn"]["lamp_cli"][-2:] = [str(named_archive), NAMED_LAMP_RELEASE]
        root = policy_path.parent
        for handle, extra in targets.items():
            folder = root / "targets" / handle
            path = folder / "policy.private.json"
            require_private_paths([root, folder.parent, folder, path])
            expected_policy = {k: extra[k] for k in ("gateway_identity", "room_id", "node_id")}
            expected_policy.update(physical_target_confirmed=True, manual_recovery_verified=True, owner_token_sha256=digest)
            actual_policy = json.loads(path.read_bytes())
            if (
                actual_policy != expected_policy
                or actual_policy["manual_recovery_verified"] is not True
                or actual_policy["physical_target_confirmed"] is not True
            ):
                raise ValueError("Additional lamp policy differs from the registered target or owner")
            # Exercise the shipped target selector without preparing or writing a device.
            cmd = [*configs["turn"]["lamp_cli"], "--target", handle, "status"]
            probe = subprocess.run(cmd, input=Path(owner).read_bytes().strip() + b"\n", capture_output=True, timeout=15)
            try:
                receipt = json.loads(probe.stdout) if probe.returncode in (0, 2) else {}
            except (ValueError, UnicodeDecodeError):
                receipt = {}
            if (
                not isinstance(receipt, dict) or not isinstance(receipt.get("status"), str)
                or type(receipt.get("write_attempts_upper_bound")) is not int
                or receipt["write_attempts_upper_bound"] < 0
            ):
                raise ValueError("The field module did not accept the enrolled lamp selector")
        configs["turn"]["additional_lamps"] = targets
        status["additional_lamps"] = {str(v["node_id"]): k for k, v in targets.items()}
    return configs


def validated_configs(profile):
    doc = json.loads(profile.read_text(encoding="utf-8-sig"))
    configs = lamp_configs(profile, doc)
    if "curtain_control" in doc:
        add_curtain_config(configs, doc, profile)
    if "channel_control" in doc:
        add_channel_config(configs, doc, profile)
    if "property_control" in doc:
        add_channel_config(configs, doc, profile, family="property")
    if "model_endpoint_sha256" in doc:
        from probe_office_model import registered_endpoint

        if "model_key_file" not in configs.get("turn", {}):
            raise ValueError("Only a configured control service can consume a model endpoint")
        turn = configs["turn"]
        endpoint = registered_endpoint(
            DATA / "read-profile", Path(turn["model_key_file"]), doc["model_endpoint_sha256"]
        )
        turn.update(endpoint)
    return configs


def add_curtain_config(configs, doc, profile):
    from provision_office_lamp_credentials import require_private_paths
    from site_curtain_turn import curtain_policy, curtain_policy_path

    control = doc["curtain_control"]
    status = configs["status"]
    turn = configs.get(
        "turn",
        {
            **{k: status[k] for k in ("actor", "thread", "expires_at")},
            "port": doc.get("ports", {}).get("turn", PORTS["turn"]),
            "environment": "office",
            "ledger": str(DATA / "turns.sqlite"),
            "model_origin": "http://127.0.0.1:18769",
        },
    )
    secrets = [Path(status["status_key_file"]).read_bytes().strip()]
    for key in ("web_key_file", "model_key_file", "owner_token_file"):
        file = (profile.parent / control[key]).resolve(strict=True)
        require_private_paths([file])
        if key in turn and turn[key] != str(file):
            raise ValueError("Controls served by the same process must use the same site credentials")
        turn[key] = str(file)
        secrets.append(file.read_bytes().strip())
    if min(map(len, secrets)) < 32 or len(set(secrets)) != 4:
        raise ValueError("Separate status, control, model and owner credentials are required")
    if "approval_parent_sha256" in control:
        turn["curtain_registration"] = control["approval_parent_sha256"]
    path = curtain_policy_path(turn)
    require_private_paths([path.parent, path])
    turn["curtain_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if "web_score_key_file" in control:
        name = control["web_score_key_file"]
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".key"):
            raise ValueError("Expected a local curtain score key filename")
        score_key = (profile.parent / name).resolve(strict=True)
        if score_key.parent != profile.parent.resolve() or not score_key.is_file():
            raise ValueError("The curtain score key must be a regular file in the private profile folder")
        require_private_paths([profile.parent, score_key])
        raw = score_key.read_bytes().strip()
        if len(raw) < 32 or raw in secrets:
            raise ValueError("Expected a dedicated web scoring credential")
        if sum(row["product_type"] == 6 for row in status.get("read_nodes", [])) != 1:
            raise ValueError("The web observation must identify exactly one registered curtain")
        turn["curtain_web_score_key_file"] = str(score_key)
    if "interface" in status:
        turn["interface"] = status["interface"]
    policy = curtain_policy(turn)
    matches = [row for row in status.get("read_nodes", [])
               if all(row[k] == policy[k] for k in ("room_id", "node_id", "product_type"))]
    if policy["gateway_identity"] != status["gateway_identity"] or len(matches) != 1:
        raise ValueError("Curtain write policy differs from the registered site inventory")
    if "curtain_web_score_key_file" in turn:
        turn["curtain_room_label"] = matches[0]["label"]
    configs["turn"] = turn


def add_channel_config(configs, doc, profile, *, family="channel"):
    from provision_office_lamp_credentials import require_private_paths
    from site_channel_turn import channel_policy, channel_policy_path

    from site_property_turn import property_policy, property_policy_path, revision_path

    control = doc[family + "_control"]
    folder = "properties" if family == "property" else "channels"
    status = configs["status"]
    path = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels" / folder / "policy.private.json"
    turn = configs.setdefault(
        "turn",
        {
            **{k: status[k] for k in ("actor", "thread", "expires_at")},
            "port": doc.get("ports", {}).get("turn", PORTS["turn"]),
            "environment": "office",
            "ledger": str(DATA / "turns.sqlite"),
        },
    )
    if family == "channel" and "approval_parent_sha256" in control:
        turn["channel_registration"] = control["approval_parent_sha256"]
        path = channel_policy_path(turn)
    if family == "property" and "approval_parent_sha256" in control:
        if "amendment_sha256" in control:
            raise ValueError("A durable room uses its own property grant")
        turn["property_registration"] = control["approval_parent_sha256"]
        path = property_policy_path(turn)
    require_private_paths([path.parent, path, profile.parent, profile])
    for option, key in (
        ("web_key_file", "web_key_file"),
        ("web_score_key_file", family + "_web_score_key_file"),
    ):
        name = control[option]
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".key"):
            raise ValueError("Expected local contact credential filename")
        file = (profile.parent / name).resolve(strict=True)
        if file.parent != profile.parent.resolve() or not file.is_file():
            raise ValueError("Contact credential outside the registered profile directory")
        require_private_paths([file])
        if key in turn and turn[key] != str(file):
            raise ValueError("Controls must agree on the site web credential")
        turn[key] = str(file)
    keys = [Path(status["status_key_file"]).read_bytes().strip()]
    keys.extend(
        Path(turn[k]).read_bytes().strip()
        for k in (
            "web_key_file",
            "owner_token_file",
            "model_key_file",
            "web_score_key_file",
            "curtain_web_score_key_file",
            "channel_web_score_key_file",
            "property_web_score_key_file",
        )
        if k in turn
    )
    if min(map(len, keys)) < 32 or len(set(keys)) != len(keys):
        raise ValueError("Contacts require distinct transport and scoring credentials")
    turn[family + "_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if family == "property" and "amendment_sha256" in control:
        revision = control["amendment_sha256"]
        require_private_paths([revision_path(path, revision)])
        turn["property_base_sha256"] = turn["property_policy_sha256"]
        turn["property_policy_sha256"] = revision
    if "interface" in status:
        turn["interface"] = status["interface"]
    policy = property_policy(turn) if family == "property" else channel_policy(turn)
    inventory = status.get("read_nodes", [])
    if policy["gateway_identity"] != status["gateway_identity"] or any(
        not any(
            all(node[k] == contact[k] for k in ("label", "room_id", "node_id", "product_type"))
            for node in inventory
        )
        for contact in policy["properties" if family == "property" else "contacts"]
    ):
        raise ValueError("Actuator policy differs from the registered site inventory")


def installed_port(kind):
    config = DATA / (kind + ".json")
    return json.loads(config.read_bytes()).get("port", PORTS[kind]) if config.is_file() else PORTS[kind]


def service_args(kind):
    if kind == "discovery":
        return ["-B", "-m", "ldm.home_autoscan", "--root", str(DATA / "discovery")]
    return [
        "-B",
        str(SCRIPTS / f"site_lamp_{kind}.py"),
        "--config",
        str(DATA / (kind + ".json")),
        "--port",
        str(installed_port(kind)),
        "--stop-directory",
        str(DATA),
    ]


def owned(kind):
    args = service_args(kind)
    for proc in psutil.process_iter(["exe", "cmdline"]):
        try:
            cmd = proc.info["cmdline"] or []
            exe = proc.info["exe"] or ""
            if os.path.normcase(exe) == os.path.normcase(PYTHON) and cmd[1:] == args:
                return proc
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def listening(proc, port):
    try:
        return any(
            c.status == psutil.CONN_LISTEN and c.laddr == ("127.0.0.1", port)
            for c in proc.net_connections(kind="inet")
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def stop(kinds):
    for kind in kinds:
        p = owned(kind)
        if p:
            (DATA / f"stop-{p.pid}").touch()
            p.wait(185)


def start_discovery():
    if not owned("discovery"):
        subprocess.Popen(
            [PYTHON, *service_args("discovery")],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True,
        )


def durable_binding(profile, doc):
    from provision_office_lamp_credentials import require_private_paths

    control = doc.get("control") or {}
    extra = "additional_lamps" in control
    if "curtain_control" in doc or "channel_control" in doc or "property_control" in doc or extra:
        room = dict(doc)
        references = []
        for family in ("curtain_control", "channel_control", "property_control"):
            if family in room:
                section = room.pop(family)
                references.append(section.get("approval_parent_sha256") if isinstance(section, dict) else None)
        if extra:
            # lamp_configs independently validates each selected lamp's site-issued policy.
            references.append(control.get("approval_parent_sha256"))
            room["control"] = {k: v for k, v in control.items() if k not in ("additional_lamps", "approval_parent_sha256")}
        parent_digest = references[0]
        if (not isinstance(parent_digest, str) or not re.fullmatch("[0-9a-f]{64}", parent_digest)
                or any(ref != parent_digest for ref in references)):
            raise ValueError("Commissioned devices must share the original approved room")
        parent = DATA / "read-profile" / f"single-lamp-{parent_digest}.json"
        if profile.parent != parent.parent:
            raise ValueError("Use the original private room profile directory")
        require_private_paths([DATA, parent.parent, parent, profile])
        raw = parent.read_bytes()
        original = json.loads(raw)
        if (hashlib.sha256(raw).hexdigest() != parent_digest or original != room):
            raise ValueError("The device configuration must preserve the original employee room")
        return durable_binding(parent, original)
    if (doc.get("grant_lifetime") != "until_revoked" or doc.get("expires_at") is not None
            or profile.parent != DATA / "read-profile" or control.get("grant_mode") != "repeatable"
            or not control.get("web_score_key_file") or "additional_lamps" in control
            or "curtain_control" in doc or "channel_control" in doc or "property_control" in doc):
        raise ValueError("Long-term access requires a registered single lamp with signed model decisions")
    require_private_paths([DATA, profile.parent, profile])
    digest = hashlib.sha256(profile.read_bytes()).hexdigest()
    proof = profile.parent / ("lamp-" + digest + ".approved")
    return {"grant_lifetime": "until_revoked", "approval_file": str(proof), "approval_digest": digest}


def write_immutable(path, contents):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(contents)
        staged = Path(out.name)
    try:
        try:
            staged.rename(path)  # Windows never replaces an existing destination.
        except FileExistsError:
            if path.read_bytes() != contents:
                raise ValueError("A previous site registration has different contents") from None
    finally:
        staged.unlink(missing_ok=True)


def manage_lamp_approval(action):
    from provision_office_lamp_credentials import require_private_paths
    from ldm.site_approval import approval_active

    pointer = DATA / "enrolled.json"
    current = Path(json.loads(pointer.read_bytes())["profile"])
    if current.parent != DATA / "read-profile":
        raise ValueError("Expected an installed private site profile")
    require_private_paths([DATA, current.parent, pointer, current])
    doc = json.loads(current.read_bytes())
    if action == "revoke-lamp":
        binding = durable_binding(current, doc)
        proof = Path(binding["approval_file"])
        if proof.exists():
            require_private_paths([proof])
            proof.rename(proof.with_suffix(".revoked"))
        stop(PORTS)
        return {"approval": "revoked", "device_commands_sent": 0}

    if doc.get("grant_lifetime") == "until_revoked":
        if not approval_active({**doc, **durable_binding(current, doc)}):
            raise ValueError("This enrollment was revoked; register a new approved grant")
        return start(current)
    if type(doc.get("expires_at")) not in (int, float) or "grant_lifetime" in doc:
        raise ValueError("Expected a previously enrolled time-limited site profile")
    status, turn = (json.loads((DATA / (k + ".json")).read_bytes()) for k in ("status", "turn"))
    if (any(doc[k] != status[k] or doc[k] != turn[k] for k in ("actor", "thread", "expires_at"))
            or turn.get("grant") != doc.get("control", {}).get("grant")
            or turn.get("target") != doc["target"] or status.get("read_nodes") != doc.get("read_nodes")
            or any(status[k] != v for k, v in doc["target"].items())):
        raise ValueError("Active employee, conversation or devices differ from the source enrollment")
    candidate = {**doc, "expires_at": None, "grant_lifetime": "until_revoked"}
    raw = json.dumps(candidate, sort_keys=True).encode("ascii")
    path = current.parent / ("single-lamp-" + hashlib.sha256(raw).hexdigest() + ".json")
    write_immutable(path, raw)
    binding = durable_binding(path, candidate)
    proof = Path(binding["approval_file"])
    if proof.with_suffix(".revoked").exists():
        raise ValueError("This grant has already been revoked")
    write_immutable(proof, binding["approval_digest"].encode("ascii"))
    require_private_paths([proof])
    configs = validated_configs(path)
    for k, old in (("status", status), ("turn", turn)):
        if configs[k] != {**old, "expires_at": None, **binding}:
            raise ValueError("Grant conversion must preserve the existing service configuration")
    stop(PORTS)
    return start(path)


def prepare_turn_ledger():
    """Use durable WAL for the installer's fixed-disk SQLite ledger when supported."""
    path = (DATA / "turns.sqlite").resolve()
    if path != DATA.resolve() / "turns.sqlite" or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:
        return
    with closing(sqlite3.connect(path, timeout=0)) as db:
        try:
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                return
            # Writers open their own connections; synchronous is connection-local.
            options = {name for (name,) in db.execute("PRAGMA compile_options")}
            if "DEFAULT_WAL_SYNCHRONOUS=2" in options and db.execute("PRAGMA synchronous").fetchone()[0] == 2:
                db.execute("PRAGMA journal_mode=WAL").fetchone()
        except sqlite3.OperationalError as exc:
            # Another reader may retain a rollback-journal snapshot during startup.
            # Let the service run in its current mode and retry on a later start.
            if exc.sqlite_errorcode & 0xff not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise


def start(profile):
    configs = validated_configs(profile)
    # Keep an existing enrollment and its processes intact on an incompatible reinstall.
    for kind in PORTS:
        active = owned(kind)
        config = DATA / (kind + ".json")
        if active and (
            kind not in configs or not config.exists() or json.loads(config.read_bytes()) != configs[kind]
        ):
            raise ValueError("Stop the previous enrollment before changing the active profile")
    started = []
    try:
        for kind, cfg in configs.items():
            port = cfg["port"]
            config = DATA / (kind + ".json")
            proc = owned(kind)
            if not proc:
                if kind == "turn" and Path(cfg["ledger"]) == DATA / "turns.sqlite":
                    prepare_turn_ledger()
                store(config, cfg)
                sub = subprocess.Popen(
                    [PYTHON, *service_args(kind)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    close_fds=True,
                )
                proc = psutil.Process(sub.pid)
                started.append(proc)
            until = time.monotonic() + 8
            while not listening(proc, port):
                if time.monotonic() >= until or not proc.is_running():
                    raise ValueError(f"{kind} process did not bind its loopback port {port}")
                time.sleep(0.15)
        store(DATA / "enrolled.json", {"profile": str(profile)})
    except BaseException:
        for proc in started:
            if proc.is_running():
                (DATA / f"stop-{proc.pid}").touch()
                proc.wait(185)
        raise
    return {"installation": "installed", "listening": list(configs), "device_commands_sent": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["install", "resume", "uninstall", "start", "status", "status-ui", "stop", "choose", "reconcile", "close-expired-open",
                 "authorize-lamp-until-revoked", "revoke-lamp"],
        default="start",
        nargs="?",
    )
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--target", help="Registered additional lamp handle for reconciliation")
    opt = parser.parse_args()
    if opt.target is not None and opt.action not in ("reconcile", "close-expired-open"):
        parser.error("--target is only valid for lamp reconciliation")
    with installation_lock():
        if opt.action in ("authorize-lamp-until-revoked", "revoke-lamp"):
            if opt.profile:
                raise ValueError("Use the currently installed employee profile")
            return manage_lamp_approval(opt.action)
        if opt.action in ("reconcile", "close-expired-open"):
            from site_lamp_turn import lamp_target_config, reconcile_closed_open

            if opt.profile:
                raise ValueError("Reconcile uses the currently installed site profile")
            profile = Path(json.loads((DATA / "enrolled.json").read_bytes())["profile"])
            config = validated_configs(profile).get("turn")
            if not config or config != json.loads((DATA / "turn.json").read_bytes()):
                raise ValueError("Active control configuration does not match enrollment")
            return reconcile_closed_open(lamp_target_config(config, opt.target),
                                         close_expired=opt.action == "close-expired-open")
        if opt.action in ("stop", "uninstall"):
            stop(PORTS)
            scanner = owned("discovery")
            if scanner:
                scanner.terminate()
                scanner.wait(15)
            if opt.action == "uninstall":
                import office_link

                for receipt in office_link.DATA.glob("MossWork-Office-Link-*.json"):
                    office_link.remove(receipt)
            return {"installation": "installed", "listening": []}
        if opt.action in ("status", "status-ui"):
            receipt_path = DATA / "discovery" / "readiness.json"
            return {
                "installation": "installed",
                "discovery": json.loads(receipt_path.read_bytes()) if receipt_path.exists() else None,
                "listening": [
                    k for k in PORTS if (process := owned(k)) and listening(process, installed_port(k))
                ],
            }
        if opt.action in ("install", "resume", "start"):
            start_discovery()
        profile = opt.profile
        if opt.action == "choose":
            picker = "Add-Type -AssemblyName System.Windows.Forms; $p=New-Object Windows.Forms.OpenFileDialog; $p.Filter='Office profile (*.json)|*.json'; if($p.ShowDialog() -eq 'OK'){[Console]::OutputEncoding=[Text.Encoding]::UTF8; [Console]::Write($p.FileName)}"
            selected = subprocess.check_output(
                ["powershell.exe", "-NoProfile", "-STA", "-Command", picker], encoding="utf-8-sig"
            ).strip()
            if not selected:
                return {"installation": "installed", "enrollment": "cancelled"}
            profile = Path(selected)
            if "site_ssh" in json.loads(profile.read_text(encoding="utf-8-sig")):
                import office_link

                return office_link.enroll(json.loads(profile.read_text(encoding="utf-8-sig")))
        if not profile:
            pointer = DATA / "enrolled.json"
            profile = (
                Path(json.loads(pointer.read_bytes())["profile"])
                if pointer.exists()
                else DATA / "site.private.json"
            )
        if not profile.is_file():
            if opt.action in ("install", "resume") and not opt.profile:
                return {
                    "installation": "installed",
                    "enrollment": "waiting_for_site_profile",
                    "device_commands_sent": 0,
                }
            raise ValueError("Select the provisioned site profile from the Start menu")
        if opt.action in ("install", "resume") and not opt.profile:
            registration = json.loads(profile.read_text(encoding="utf-8-sig"))
            if registration.get("grant_lifetime") == "until_revoked":
                binding = durable_binding(profile, registration)
                if Path(binding["approval_file"]).with_suffix(".revoked").is_file():
                    return {"installation": "installed", "enrollment": "revoked", "device_commands_sent": 0}
            expiry = registration["expires_at"]
            if type(expiry) in (int, float) and expiry <= time.time():
                return {"installation": "installed", "enrollment": "expired", "device_commands_sent": 0}
        return start(profile.resolve(strict=True))


if __name__ == "__main__":
    try:
        result = main()
        code = 0
    except (OSError, ValueError, KeyError, TypeError, psutil.Error) as err:
        result = {"installation": "setup_error", "reason": str(err)[:220]}
        code = 1
    print(json.dumps(result, ensure_ascii=True))
    if sys.argv[1:2] in (["start"], ["choose"], ["status-ui"]):
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            None, json.dumps(result, ensure_ascii=False, indent=2), "MossWork Office Gateway", 0
        )
    sys.exit(code)
