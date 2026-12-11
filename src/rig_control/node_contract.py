"""Network-node identity and local runtime route receipts.

An Orchestration service owns one machine.  It names local runtime ports; Gateway
owns the trusted network origin used to reach that node.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

NODE_SCHEMA = "orchestration-node/1"
ROUTE_SCHEMA = "orchestration-runtime-route/1"
_NODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True)
class Node:
    node_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not _NODE_ID.fullmatch(self.node_id):
            raise ValueError("node_id must be 1-128 letters, digits, dots, underscores, or hyphens")

    def descriptor(self) -> dict:
        return {
            "schema": NODE_SCHEMA,
            "node_id": self.node_id,
            "scope": "one-machine",
            "runtime_route_schema": ROUTE_SCHEMA,
        }

    def route(self, port: int) -> dict:
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("runtime port must be an integer from 1 through 65535")
        return {"schema": ROUTE_SCHEMA, "node_id": self.node_id, "port": port}
