"""Compare office-local and forwarded MossWork readiness on the respective PCs.

Run with "office" on the jump host, "forwarded" on the maintenance PC.
This samples HTTP readiness only, never a chat, model or device command.
"""

import argparse
import http.client
import json
import time
from statistics import median

PORTS = {"office": 18775, "forwarded": 18777}


def probe(port):
    if port not in PORTS.values():
        raise ValueError("unknown local office endpoint")
    samples = []
    for _ in range(5):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=7)
        try:
            for _ in range(3):
                before = conn.sock
                start = time.perf_counter_ns()
                conn.request("GET", "/api/health/ready", headers={
                    "Cache-Control": "no-cache", "Accept": "application/json"})
                response = conn.getresponse()
                content = response.read(65536)
                if response.status != 200 or len(content) >= 65536:
                    raise ValueError("invalid readiness response")
                data = json.loads(content)
                elapsed = (time.perf_counter_ns() - start) / 1_000_000
                if data.get("checks", {}).get("database") is not True:
                    raise ValueError("database not ready")
                samples.append({"ms": elapsed, "steady": before is not None and conn.sock is before})
                time.sleep(0.18)
        finally:
            conn.close()
        time.sleep(0.35)
    return samples


def summarize(samples):
    if (len(samples) != 15 or any(
        s.get("ok", True) is not True or type(s.get("steady")) is not bool
        or type(s.get("ms")) not in (float, int) or not 0 <= s["ms"] < float("inf")
        for s in samples
    )):
        raise ValueError("expected fifteen successful readiness checks")
    report = {}
    for name, reuse in (("all", None), ("reuse_unconfirmed", False), ("reused", True)):
        values = [s["ms"] for s in samples if reuse is None or s["steady"] is reuse]
        report[name] = {"count": len(values)}
        if values:
            report[name].update(min_ms=round(min(values), 2), median_ms=round(median(values), 2),
                                max_ms=round(max(values), 2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", choices=PORTS)
    args = parser.parse_args()
    try:
        times = summarize(probe(PORTS[args.entry]))
    except (OSError, http.client.HTTPException, ValueError, AttributeError) as error:
        # Exception messages can contain a response body. Only identify the
        # entry and class of failure, and never rank a partially sampled run.
        parser.error(f"{args.entry} health check failed ({type(error).__name__}), no latency comparison available")
    print(json.dumps({"entry": args.entry, "readiness_http": times}, indent=2))


if __name__ == "__main__":
    main()
