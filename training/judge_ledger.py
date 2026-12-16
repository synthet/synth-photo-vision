"""Persist a reservation before every provider call, including retries and Jev."""
from collections import Counter
import json
import sqlite3
import time


class Ledger:
    def __init__(self, folder, contract, resume):
        path = folder / "requests.sqlite"
        if resume and not path.is_file():
            raise ValueError("missing request history")
        self.db = sqlite3.connect(path)
        self.limit = contract["max_calls"]
        self.retries = contract["retries"]
        self.sent = Counter()
        encoded = json.dumps(contract, sort_keys=True)
        if resume:
            if self.db.execute("SELECT config FROM settings").fetchone() != (encoded,):
                self.db.close()
                raise ValueError("resume requires identical inputs, models and budgets")
        else:
            with self.db:
                self.db.execute("CREATE TABLE settings(config TEXT)")
                self.db.execute("INSERT INTO settings VALUES (?)", (encoded,))
                self.db.execute("CREATE TABLE calls(item TEXT, judge TEXT, attempt INTEGER, reply TEXT, "
                                "PRIMARY KEY(item, judge, attempt))")

    def call(self, item, judge, invoke):
        if not isinstance(item, str) or not item.strip():
            raise ValueError("image ID must be a nonempty string")
        for attempt in range(self.retries + 1):
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                key = (item, judge, attempt)
                prior = self.db.execute("SELECT reply FROM calls WHERE item=? AND judge=? AND attempt=?", key).fetchone()
                if prior and prior[0] is None:
                    raise RuntimeError("unconfirmed provider call, refusing to bill twice")
                if not prior:
                    if self.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0] >= self.limit:
                        raise RuntimeError("request limit reached")
                    self.db.execute("INSERT INTO calls VALUES (?,?,?,NULL)", key)
            if prior:
                reply = json.loads(prior[0])
            else:
                if attempt:
                    time.sleep(2 ** attempt)
                self.sent[judge] += 1
                reply = invoke()
                with self.db:
                    self.db.execute("UPDATE calls SET reply=? WHERE item=? AND judge=? AND attempt=?",
                                    (json.dumps(reply, allow_nan=False), *key))
            if reply.get("failure") not in {"rate_limited", "transient"}:
                break
        return reply

    def settle(self):
        """Close calls a stopped run left open. They stay counted and are never sent again."""
        with self.db:
            self.db.execute("UPDATE calls SET reply=? WHERE reply IS NULL", (json.dumps(dict(failure="unconfirmed")),))

    def verify(self, item, evidence):
        if not isinstance(item, str) or not item.strip():
            raise ValueError("invalid image ID")
        saved = {}
        for judge, reply in self.db.execute(
            "SELECT judge,reply FROM calls WHERE item=? ORDER BY attempt", (item,)
        ):
            if reply is None:
                raise ValueError("unfinished judgment")
            saved[judge] = json.loads(reply)
        if not saved or saved != evidence:
            raise ValueError("panel evidence does not match the request ledger")

    def summary(self):
        costs = []
        for (raw,) in self.db.execute("SELECT reply FROM calls"):
            costs.append(json.loads(raw).get("costUsd") if raw else None)
        return dict(calls=len(costs), reported_usd=sum(c for c in costs if c is not None),
                    unpriced_calls=costs.count(None))

    def close(self):
        self.db.close()
