"""Pack a trained speaker readout with the existing pinned power review, offline."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from home_power_veto import AttributedPower, load_veto


def pack(primary, primary_digest, projections, *, pause=None):
    """Use the order returned by fit: purpose, last utterance token, mean utterance."""
    import numpy as np

    center, weights = load_veto(primary, primary_digest)
    if len(projections) != 3:
        raise ValueError("Expected three speech views")
    optional = {}
    if pause is not None:
        if len(pause) != 3:
            raise ValueError("Expected three pause views")
        optional = {"pause_centers": np.stack([c for c, _ in pause]),
                    "pause_weights": np.stack([w for _, w in pause])}
    payload = BytesIO()
    np.savez(payload, center=center, weights=weights,
             speech_centers=np.stack([c for c, _ in projections]),
             speech_weights=np.stack([w for _, w in projections]), **optional)
    raw = payload.getvalue()
    digest = sha256(raw).hexdigest()
    with TemporaryDirectory() as tmp:
        check = Path(tmp) / "power.npz"
        check.write_bytes(raw)
        model = load_veto(check, digest, allow_attribution=True)
        if not isinstance(model, AttributedPower) or (model.pause is None) != (pause is None):
            raise ValueError("Speech views missing from the new bundle")
    return raw, digest


def read_view(path, expected):
    import numpy as np

    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Speech view digest mismatch")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        if sorted(archive.files) != ["center", "weight"]:
            raise ValueError("Invalid speech view")
        return archive["center"], archive["weight"]


def main(argv=None):
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("primary", "purpose", "end", "mean"):
        parser.add_argument("--" + key, nargs=2, metavar=("PATH", "SHA256"), required=True)
    for key in ("pause-purpose", "pause-end", "pause-mean"):
        parser.add_argument("--" + key, nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    views = [read_view(*pair) for pair in (args.purpose, args.end, args.mean)]
    pause = [read_view(*pair) for pair in (args.pause_purpose, args.pause_end, args.pause_mean) if pair]
    raw, digest = pack(*args.primary, views, pause=pause or None)
    with open(args.output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(raw)
    print(digest)


if __name__ == "__main__":
    main()
