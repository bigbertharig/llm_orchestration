# Orchestration node architecture

One Orchestration service owns one machine. It discovers that machine's resources, admits work,
allocates memory and accelerators, starts local runtimes, and records lifecycle receipts. AMD and
NVIDIA devices on one heterogeneous runtime host belong to the same node and can participate in a
locally supported mixed runtime. DGX Spark and Apple Silicon machines are separate nodes running
independent llama servers.

## Active contract

The control service publishes `orchestration-node/1` with a stable `node_id` and one-machine scope.
`ORCHESTRATION_NODE_ID` is required at service startup; there is no implicit local node.
Runtime preparation returns `orchestration-runtime-route/1`:

```json
{
  "schema": "orchestration-runtime-route/1",
  "node_id": "big-bertha",
  "port": 11434
}
```

The receipt contains no hostname or URL. Gateway owns the trusted network mapping for each node. A
model runtime belongs to one node for its complete lifetime; cross-node tensor splitting is outside
this contract.

## Source layout sequence

The repository stays unified while the active `rig_control` package is separated behind contracts:

1. `node_contract.py` defines node identity and logical runtime routes.
2. The existing Manager and rig transport remain the Linux node implementation.
3. Accelerator discovery and fit move behind node-local backend adapters.
4. Memory-domain fixtures cover discrete VRAM and unified system memory.
5. Native CUDA-unified and Metal adapters are added when their machines are available.

The package name remains `rig_control` during this extraction so the node contract can land without a
simultaneous service and deployment rename. A later package rename follows the adapter boundary and
keeps one implementation path.
