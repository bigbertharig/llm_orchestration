import pytest

from rig_control.node_contract import Node


def test_node_descriptor_and_route_are_logical_not_network_addresses():
    node = Node("big-bertha")
    assert node.descriptor()["scope"] == "one-machine"
    assert node.route(11434) == {
        "schema": "orchestration-runtime-route/1",
        "node_id": "big-bertha",
        "port": 11434,
    }
    assert "url" not in node.route(11434)


@pytest.mark.parametrize("value", ["", "has space", "/path", "x" * 129])
def test_invalid_node_identity_fails(value):
    with pytest.raises(ValueError):
        Node(value)


@pytest.mark.parametrize("port", [0, 65536, "11434", True])
def test_invalid_runtime_port_fails(port):
    with pytest.raises(ValueError):
        Node("node").route(port)
