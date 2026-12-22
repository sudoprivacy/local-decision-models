"""Build the user-scoped, offline office gateway MSI with pinned deployment inputs."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import tomllib
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = "0.3.123"
UPGRADE = uuid.UUID("9758f762-14a1-41b8-94f6-5ed5e1184786")
PYTHON = (
    "https://www.python.org/ftp/python/3.13.17/python-3.13.17-embed-amd64.zip",
    "9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38",
)
WIX = (
    "https://github.com/wixtoolset/wix3/releases/download/wix3141rtm/wix314-binaries.zip",
    "6ac824e1642d6f7277d0ed7ea09411a508f6116ba6fae0aa5f2c7daa2ff43d31",
)


def artifact(cache, url, expected):
    path = cache / url.rsplit("/", 1)[1]
    if not path.is_file():
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Download digest mismatch: {path.name}")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Cached digest mismatch: {path.name}")
    return path


def prepare(cache, app):
    runtime = app / "runtime"
    with zipfile.ZipFile(artifact(cache, *PYTHON)) as z:
        z.extractall(runtime)
    (runtime / "python313._pth").write_text(
        "python313.zip\n.\nLib/site-packages\n../src\n../scripts\n", encoding="ascii"
    )
    packages = tomllib.loads((ROOT / "scripts/home_lan.py.lock").read_text(encoding="utf-8"))["package"]
    for pkg in packages:
        (wheel,) = [
            w
            for w in pkg["wheels"]
            if w["url"].endswith(("-none-any.whl", "-cp313-cp313-win_amd64.whl", "-cp37-abi3-win_amd64.whl"))
        ]
        with zipfile.ZipFile(artifact(cache, wheel["url"], wheel["hash"].removeprefix("sha256:"))) as z:
            z.extractall(runtime / "Lib/site-packages")
    sources = {
        "src/ldm": (
            ROOT / "src/ldm",
            ["__init__.py", "contracts.py", "data.py", "home_autoscan.py", "home_connect.py",
             "home_profile.py", "home_setup.py", "lan_interfaces.py", "lan_probe.py", "windows_ipv4.py", "site_approval.py", "yeelight.py", "yeelight_room.py", "yeelight_discovery.py"],
        ),
        "scripts": (
            ROOT / "scripts",
            [
                "site_lamp_status.py",
                "site_lamp_turn.py",
                "compare_lamp_baseline.py",
                "reconcile_late_group.py",
                "probe_office_model.py",
                "check_office_room_read.py",
                "register_office_scene.py",
                "site_scene_curtain.py",
                "site_curtain_turn.py",
                "site_channel_turn.py",
                "site_property_turn.py",
                "site_server.py",
                "site_field_process.py",
                "provision_office_lamp_credentials.py",
                "compare_lamp_observations.py",
                "enroll_office_lamp.py",
                "activate_office_named_lamps.py",
                "activate_office_actuators.py",
                "enroll_office_actuators.py",
                "enable_office_curtain.py",
                "enable_office_contacts.py",
                "enable_office_properties.py",
                "amend_office_kelvin.py",
                "office_inventory.py",
            ],
        ),
    }
    for dest, (folder, files) in sources.items():
        target = app / dest
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copyfile(folder / name, target / name)
    for name in ("office_site.py", "field_cli.py", "absolute_lamp.py", "group_lamp_power.py", "office_link.py"):
        shutil.copyfile(Path(__file__).with_name(name), app / "scripts" / name)
    shutil.copyfile(ROOT / "plugins/office-lamp/lamp_score_receipt.py", app / "scripts/lamp_score_receipt.py")
    shutil.copyfile(ROOT / "plugins/office-lamp/office_scene_plan.py", app / "scripts/office_scene_plan.py")
    shutil.copyfile(Path(__file__).with_name("site-profile.example.json"), app / "site-profile.example.json")


def wix_source(app):
    def child(parent, tag, **attrs):
        return ET.SubElement(parent, tag, attrs)

    def stable(kind, label):
        return kind + uuid.uuid5(UPGRADE, label).hex

    doc = ET.Element("Wix", xmlns="http://schemas.microsoft.com/wix/2006/wi")
    product = child(
        doc,
        "Product",
        Id=str(uuid.uuid5(UPGRADE, "product/" + VERSION)),
        Name="MossWork Office Gateway",
        Language="1033",
        Version=VERSION,
        Manufacturer="Local Decision Models",
        UpgradeCode=str(UPGRADE),
    )
    child(
        product, "Package", InstallerVersion="500", Compressed="yes", InstallScope="perUser", Platform="x64"
    )
    child(
        product,
        "MajorUpgrade",
        Schedule="afterInstallInitialize",
        DowngradeErrorMessage="A newer version is already installed.",
    )
    child(product, "MediaTemplate", EmbedCab="yes", CompressionLevel="mszip")
    child(product, "Property", Id="PROFILEPATH", Secure="yes")
    child(product, "Property", Id="LINKPROFILE", Secure="yes")
    child(product, "Property", Id="MSIRESTARTMANAGERCONTROL", Value="Disable")
    feature = child(product, "Feature", Id="Gateway", Title="Office Gateway", Level="1")
    target = child(product, "Directory", Id="TARGETDIR", Name="SourceDir")
    local = child(target, "Directory", Id="LocalAppDataFolder")
    ins = child(local, "Directory", Id="INSTALLDIR", Name="MossWork Office Gateway")
    start = child(target, "Directory", Id="ProgramMenuFolder")
    menu = child(start, "Directory", Id="OfficeGatewayMenu", Name="MossWork Office Gateway")
    ids = {}

    def component(directory, label):
        cid = stable("C", label)
        comp = child(
            directory, "Component", Id=cid, Guid=str(uuid.uuid5(UPGRADE, "component/" + label)), Win64="yes"
        )
        child(
            comp,
            "RegistryValue",
            Root="HKCU",
            Key="Software\\LocalDecisionModels\\OfficeGateway\\Components",
            Name=cid,
            Value="1",
            Type="integer",
            KeyPath="yes",
        )
        child(feature, "ComponentRef", Id=cid)
        return comp

    def walk(source, directory):
        rel = source.relative_to(app).as_posix()
        comp = component(directory, rel)
        child(comp, "RemoveFolder", Id=stable("R", rel), On="uninstall")
        for f in sorted(source.iterdir()):
            key = f.relative_to(app).as_posix()
            if f.is_dir():
                walk(f, child(directory, "Directory", Id=stable("D", key), Name=f.name))
            else:
                ids[key] = stable("F", key)
                child(comp, "File", Id=ids[key], Name=f.name, Source=str(f))

    walk(app, ins)
    entry = r"[INSTALLDIR]scripts\office_site.py"
    comp = component(menu, "start-menu")
    child(
        comp,
        "RegistryValue",
        Root="HKCU",
        Key=r"Software\Microsoft\Windows\CurrentVersion\Run",
        Name="MossWork Office Gateway",
        Type="string",
        Value=f'"[INSTALLDIR]runtime\\pythonw.exe" -B "{entry}" resume',
    )
    child(comp, "RemoveFolder", Id="RemoveStartMenu", On="uninstall")
    for act, label in [
        ("choose", "Enroll site profile"),
        ("start", "Start office gateway"),
        ("status-ui", "Office gateway status"),
    ]:
        child(
            comp,
            "Shortcut",
            Id=stable("S", act),
            Name=label,
            Target=r"[INSTALLDIR]runtime\pythonw.exe",
            Arguments=f'-B "{entry}" {act}',
            WorkingDirectory="INSTALLDIR",
        )
    sequence = child(product, "InstallExecuteSequence")
    for key, args, when, placement in [
        ("StopGateway", "uninstall", 'REMOVE="ALL" AND NOT UPGRADINGPRODUCTCODE', {"Before": "RemoveFiles"}),
        ("StopForUpgrade", "stop", 'REMOVE="ALL" AND UPGRADINGPRODUCTCODE', {"Before": "StopGateway"}),
        ("StartGateway", "install", "NOT REMOVE AND NOT PROFILEPATH", {"After": "InstallFiles"}),
        (
            "EnrollGateway",
            'install --profile "[PROFILEPATH]"',
            "NOT REMOVE AND PROFILEPATH",
            {"After": "StartGateway"},
        ),
    ]:
        child(
            product,
            "CustomAction",
            Id=key,
            FileKey=ids["runtime/python.exe"],
            ExeCommand=f'-B "{entry}" {args}',
            Execute="deferred",
            Impersonate="yes",
            Return="check",
        )
        child(sequence, "Custom", Action=key, **placement).text = when
    child(
        product,
        "CustomAction",
        Id="EnrollWebLink",
        FileKey=ids["runtime/python.exe"],
        ExeCommand=r'-B "[INSTALLDIR]scripts\office_link.py" enroll "[LINKPROFILE]"',
        Execute="deferred",
        Impersonate="yes",
        Return="check",
    )
    child(
        sequence, "Custom", Action="EnrollWebLink", After="EnrollGateway"
    ).text = "NOT REMOVE AND LINKPROFILE"
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    cache = args.cache.resolve()
    output = args.output.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix="office-build-") as tmp:
        work = Path(tmp)
        wix = work / "wix"
        with zipfile.ZipFile(artifact(cache, *WIX)) as archive:
            archive.extractall(wix)
        app = work / "app"
        prepare(cache, app)
        wxs = work / "gateway.wxs"
        ET.ElementTree(wix_source(app)).write(wxs, encoding="utf-8", xml_declaration=True)
        subprocess.run(
            [wix / "candle.exe", "-nologo", "-arch", "x64", "-out", work / "gateway.wixobj", wxs], check=True
        )
        msi = work / f"MossWork-Office-Gateway-{VERSION}-x64.msi"
        subprocess.run(
            [wix / "light.exe", "-nologo", "-spdb", "-out", msi, work / "gateway.wixobj"], check=True
        )
        final = output / msi.name
        shutil.copyfile(msi, final)
        digest = hashlib.sha256(final.read_bytes()).hexdigest()
        final.with_suffix(".msi.sha256").write_text(f"{digest}  {final.name}\n", encoding="ascii")
        print(f"{final}  sha256={digest}")


if __name__ == "__main__":
    main()
