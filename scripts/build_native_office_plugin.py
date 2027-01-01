"""Reproducible office-lamp bundle without runtime configuration or secrets."""
import hashlib
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = (
    "booking_dates.py", "booking_plan.py", "lamp_review.py", "lamp_score_receipt.py",
    "main.py", "mixed_lamps.py", "native_review.py", "office_booking.py", "office_scene_plan.py",
    "plugin.yaml", "power_delivery.py", "requirements.txt", "room_batch.py", "room_power_history.py",
    "room_scene.py",
)


def build(output):
    source = Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"
    with ZipFile(output, "x") as archive:
        for name in FILES:
            data = (source / name).read_text("utf8").encode("utf8")
            if name.endswith(".py"):
                compile(data, name, "exec")
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return hashlib.sha256(Path(output).read_bytes()).hexdigest()


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
