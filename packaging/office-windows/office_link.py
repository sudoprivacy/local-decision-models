"""Install the web host's scoped OpenSSH connection as a per-user Windows task."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

DATA = Path(os.environ.get("LOCALAPPDATA", ".")) / "LocalDecisionModels" / "OfficeGateway" / "links"


def arguments(profile):
    alias = profile["site_ssh"]
    if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", alias):
        raise ValueError("Supply an enrolled SSH host alias")
    mode = profile["mode"]
    if mode not in ("status", "control", "web_scored_control"):
        raise ValueError("Select status, control or web_scored_control")
    allowed = {"site_ssh", "mode", "local_status_port", "forward_web_ui"}
    ports = [profile.get("local_status_port", 18774)]
    if mode in ("control", "web_scored_control"):
        allowed.add("local_control_port")
        ports.append(profile.get("local_control_port", 18773))
    if mode == "control":
        allowed.add("local_model_port")
        ports.append(profile.get("local_model_port", 18769))
    if set(profile) - allowed:
        raise ValueError("Unexpected link profile fields")
    forward_web_ui = profile.get("forward_web_ui", False)
    if type(forward_web_ui) is not bool:
        raise ValueError("forward_web_ui must be a boolean")
    if forward_web_ui and 18768 in ports:
        raise ValueError("The MossWork web port 18768 conflicts with a configured port")
    if any(type(p) is not int or not 1024 <= p <= 65535 for p in ports) or len(set(ports)) != len(ports):
        raise ValueError("Select distinct unprivileged loopback ports")
    args = [
        "-nNT",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-L",
        f"127.0.0.1:{ports[0]}:127.0.0.1:18774",
    ]
    if mode in ("control", "web_scored_control"):
        args.extend(("-L", f"127.0.0.1:{ports[1]}:127.0.0.1:18770"))
    if mode == "control":
        args.extend(("-R", f"127.0.0.1:18769:127.0.0.1:{ports[2]}"))
    if forward_web_ui:
        args.extend(("-R", "127.0.0.1:18768:127.0.0.1:18768"))
    return [*args, alias]


def identity():
    system = Path(os.environ["SystemRoot"]) / "System32"
    output = subprocess.check_output([system / "whoami.exe", "/user", "/fo", "csv", "/nh"])
    sid = next(csv.reader(output.decode("mbcs").splitlines()))[-1]
    if not re.fullmatch(r"S-1-[0-9-]+", sid):
        raise ValueError("Cannot identify current Windows user")
    return sid


def task_name(sid, alias):
    digest = hashlib.sha256((sid + "/" + alias.lower()).encode()).hexdigest()[:24]
    return "MossWork-Office-Link-" + digest


def task_xml(sid, executable, args):
    root = ET.Element("Task", version="1.2", xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task")
    triggers = ET.SubElement(root, "Triggers")
    event = ET.SubElement(triggers, "LogonTrigger")
    ET.SubElement(event, "UserId").text = sid
    timer = ET.SubElement(triggers, "TimeTrigger")
    repeat = ET.SubElement(timer, "Repetition")
    ET.SubElement(repeat, "Interval").text = "PT1M"
    ET.SubElement(timer, "StartBoundary").text = (datetime.now() + timedelta(seconds=5)).isoformat(
        timespec="seconds"
    )
    principal = ET.SubElement(ET.SubElement(root, "Principals"), "Principal", id="Operator")
    for tag, value in (("UserId", sid), ("LogonType", "InteractiveToken"), ("RunLevel", "LeastPrivilege")):
        ET.SubElement(principal, tag).text = value
    settings = ET.SubElement(root, "Settings")
    for tag, value in (
        ("MultipleInstancesPolicy", "IgnoreNew"),
        ("DisallowStartIfOnBatteries", "false"),
        ("StopIfGoingOnBatteries", "false"),
        ("StartWhenAvailable", "true"),
        ("ExecutionTimeLimit", "PT0S"),
    ):
        ET.SubElement(settings, tag).text = value
    restart = ET.SubElement(settings, "RestartOnFailure")
    ET.SubElement(restart, "Interval").text = "PT1M"
    ET.SubElement(restart, "Count").text = "999"
    action = ET.SubElement(ET.SubElement(root, "Actions", Context="Operator"), "Exec")
    ET.SubElement(action, "Command").text = str(executable)
    ET.SubElement(action, "Arguments").text = subprocess.list2cmdline(args)
    return ET.tostring(root, encoding="utf-16", xml_declaration=True)


def enroll(profile):
    args = arguments(profile)
    sid = identity()
    name = task_name(sid, profile["site_ssh"])
    system = Path(os.environ["SystemRoot"]) / "System32"
    ssh = system / "OpenSSH" / "ssh.exe"
    if not ssh.is_file():
        raise ValueError("The Windows OpenSSH client is required")
    DATA.mkdir(parents=True, exist_ok=True)
    receipt = DATA / (name + ".json")
    task = str(system / "schtasks.exe")
    current = subprocess.run([task, "/Query", "/TN", name, "/XML"], capture_output=True)
    exists = current.returncode == 0
    if exists and (not receipt.exists() or json.loads(receipt.read_bytes()) != profile):
        raise ValueError("Remove the existing link before changing its enrollment")
    repair = False
    if exists:
        # schtasks can emit the current OEM encoding despite its UTF-16 XML declaration.
        raw = current.stdout
        xml_text = raw.decode("utf-16") if b"\0" in raw[:30] else raw.decode("mbcs")
        definition = ET.fromstring(xml_text.lstrip("\ufeff"))
        actual = definition.findall("./{*}Actions/{*}Exec")
        if (
            len(actual) != 1
            or os.path.normcase(actual[0].findtext("{*}Command", "")) != os.path.normcase(str(ssh))
            or actual[0].findtext("{*}Arguments") != subprocess.list2cmdline(args)
        ):
            raise ValueError("Scheduled action differs from the registered OpenSSH command")
        repair = definition.find("./{*}Triggers/{*}TimeTrigger/{*}Repetition/{*}Interval") is None
    if not exists or repair:
        with tempfile.TemporaryDirectory(dir=DATA) as directory:
            xml = Path(directory) / "link.xml"
            xml.write_bytes(task_xml(sid, ssh, args))
            # Keep an ownership record before registration so an interrupted install is recoverable.
            pending = Path(directory) / "profile.json"
            pending.write_text(json.dumps(profile), encoding="utf-8")
            os.replace(pending, receipt)
            subprocess.run(
                [task, "/Create", "/TN", name, "/XML", str(xml), *(["/F"] if repair else [])], check=True
            )
    subprocess.run([task, "/Run", "/TN", name], check=True)
    return {"mode": profile["mode"], "task_started": True}


def remove(profile_path):
    profile = json.loads(profile_path.read_bytes())
    arguments(profile)
    name = task_name(identity(), profile["site_ssh"])
    if profile_path.name != name + ".json":
        raise ValueError("Link enrollment does not belong to this user")
    task = str(Path(os.environ["SystemRoot"]) / "System32/schtasks.exe")
    if subprocess.run([task, "/Query", "/TN", name], capture_output=True).returncode == 0:
        subprocess.run([task, "/End", "/TN", name], capture_output=True)
        subprocess.run([task, "/Delete", "/TN", name, "/F"], check=True)
    profile_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["enroll", "remove"])
    parser.add_argument("profile", type=Path)
    opts = parser.parse_args()
    config = json.loads(opts.profile.read_bytes())
    arguments(config)
    if opts.action == "enroll":
        print(json.dumps(enroll(config)))
    else:
        remove(DATA / (task_name(identity(), config["site_ssh"]) + ".json"))
