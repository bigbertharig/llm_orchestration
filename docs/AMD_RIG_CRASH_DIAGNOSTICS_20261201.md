# AMD rig outage diagnostics (2026-12-01)

## Incident

The GPU host stopped responding while a Gemma 3 4B Q4 Vulkan endpoint test
was running on the second RX Vega 64 (PCI 0000:13:00.0). The host did not
answer ping or ARP from the directly connected Pi. A physical restart restored
access at 18:22:30 MST. Both AMD render nodes (renderD133 and renderD134)
returned; Docker had no running containers.

The previous boot's final journal entry was at 17:34:24 MST. Its final kernel
entry was at 17:34:01 MST (ordinary Docker virtual-interface setup). There
were no logged AMD GPU resets, PCIe AER errors, OOM events, thermal trips,
kernel panic, or NIC link loss between 17:25 and the final entry. Earlyoom
reported about 98% host memory available shortly before the outage. The
journal has no normal shutdown sequence. These facts are consistent with an
abrupt host halt or power loss, but do not identify which occurred or prove
that the Gemma load caused it. The preceding Qwen3 8B run completed.

The full previous-boot kernel journal and 17:25-to-end system journal are
preserved on the Pi at:
`~/.local/state/llm_orchestration/incidents/2026-12-01/`.
The GPU host has persistent journald storage. `/sys/fs/pstore` was empty
after the restart. There is currently no BMC or documented remote power path.

## Pi-side witness

`scripts/rig_crash_witness.py` runs in two modes:

- `snapshot` runs on the GPU host and emits one JSON object with its boot ID,
  uptime, load average, both AMD cards' power, temperature, utilization and
  VRAM, and any missing AMD PCI IDs. It reads only local system interfaces.
- `watch` runs on the Pi, calls the host snapshot through SSH, and appends
  each success or failure to a daily JSONL file on the Pi. It syncs each
  record to disk. A failed host connection is evidence of lost reachability;
  it does not, by itself, identify a power failure.
- `mark` appends an experiment phase or outcome event to the same file.

The Pi user service `scripts/systemd/rig-amd-witness.service` is installed
as `~/.config/systemd/user/rig-amd-witness.service`, enabled and running.
The Pi user has lingering enabled, so the service starts after a Pi reboot.
Its normal interval is 10 seconds; high-resolution benchmark telemetry
remains attached to each individual run.

Daily logs live at:
`~/.local/state/llm_orchestration/amd_rig_witness-YYYY-MM-DD.jsonl`.
They are outside the repository and currently have no automatic retention
limit. Review storage before leaving the witness running for many months.

Useful commands on the Pi:

```bash
systemctl --user status rig-amd-witness.service
tail -n 5 ~/.local/state/llm_orchestration/amd_rig_witness-$(date -u +%F).jsonl
python3 ~/llm_orchestration/scripts/rig_crash_witness.py mark \
  --output ~/.local/state/llm_orchestration/amd_rig_witness.jsonl \
  --event test-start --detail 'model, card, container, run ID'
```

After another outage, preserve the Pi witness file before retrying loads.
After the host returns, compare its new boot ID and uptime with the last
successful Pi sample, inspect `journalctl -b -1 -k`, and check
`sudo ls /sys/fs/pstore`. A sudden end in both host journal and Pi samples
may still need physical power, motherboard, PSU, or serial-console evidence
to distinguish power loss from a hard lock.
