"""Instrument the native room scorer in an isolated job and keep its dispatch disabled."""

from contextlib import contextmanager
import json
from unittest.mock import patch

from probe_lamp_field_pair import assemble, probe


@contextmanager
def trace_selection(scorer):
    calls = []
    original = scorer.choose

    def choose(state, question, options, **kwargs):
        decision, elapsed = original(state, question, options, **kwargs)
        calls.append({"question": question, "choice": decision, "options": list(options)})
        return decision, elapsed

    with patch.object(scorer, "choose", choose):
        yield calls


def instrument(provider, directory):
    original = provider.Scorer.observed_room

    def observe(self, text, room):
        with trace_selection(self) as calls:
            baseline = original(self, text, room)
        try:
            votes, elapsed = probe(self, text, room)
        except provider.TiedDecision as tie:
            votes, elapsed = {}, tie.elapsed_ms
        plans = {order: {method: assemble(winners, method)
                         for method in ("joint", "separate", "agreement")} for order, winners in votes.items()}
        with (directory / "probe.private.jsonl").open("a", encoding="utf8") as out:
            out.write(json.dumps(dict(text=text, calls=calls, votes=votes, plans=plans, ms=elapsed),
                                 ensure_ascii=False) + "\n")
        return baseline

    provider.Scorer.observed_room = observe


def replay(rows, submit, output, trace_file):
    for row in rows:
        offset = trace_file.stat().st_size if trace_file.is_file() else 0
        schema, body = row["frame"]["system"].split("\n", 1)
        raw = row["frame"]["user"]
        result = submit(raw, schema, json.loads(body))["answer"]
        if result["executed"] is not False or result["observed_at"] != json.loads(body)["room"]["observed_at"]:
            raise ValueError("Not the expected advice-only observation")
        traces = []
        if trace_file.is_file():
            with trace_file.open("rb") as f:
                f.seek(offset)
                traces = [json.loads(line) for line in f]
            if any(t.pop("text") != raw for t in traces):
                raise ValueError("Trace belongs to another employee request")
        output.write(json.dumps({"case": row["case"], "kind": row["kind"], "expected": row["expected"],
                                 "answer": result, "traces": traces}, ensure_ascii=False) + "\n")
        output.flush()
