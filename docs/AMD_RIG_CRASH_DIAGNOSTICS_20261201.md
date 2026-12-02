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

`scripts/rig_crash_witness.py` runs in three modes:

- `snapshot` runs on the GPU host and emits one JSON object with its boot ID,
  uptime, load average, both AMD cards' power, temperature, utilization and
  VRAM, and any missing AMD PCI IDs. It reads only local system interfaces.
- `watch` runs on the Pi, calls the host snapshot through SSH, and appends
  each success or failure to a daily JSONL file on the Pi. It syncs each
  record to disk. A failed host connection is evidence of lost reachability;
  it does not, by itself, identify a power failure.
- `mark` appends an experiment phase or outcome event to the same file.

The Pi user service `scripts/systemd/rig-amd-witness.service` is installed
as `~/.config/systemd/user/rig-amd-witness.service`. It ran during the
second incident below. It is now disabled and stopped until PSU repair.
The Pi user has lingering enabled, so an enabled service starts after a Pi reboot.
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

## Second incident: GPU PSU shutoff at 18:45 MST

During the first round of an eight-round dual-AMD endurance test, the user
heard a click and confirmed that one of the two PSUs switched off. The
motherboard and CPU stayed online. At 18:44:59 MST, the Pi witness still
recorded 65 C / 176 W for AMD 0000:0b:00.0 and 73 C / 219 W for AMD
0000:13:00.0. At 18:45:00 it recorded 511 C and 1072.741824 W on both.
Those are invalid sensor outputs from inaccessible GPUs, not physical heat
or power measurements.

At the same second, the host kernel reported NVIDIA Xid 79 ("GPU has fallen
off the bus") for PCI 0000:0f:00.0. At 18:45:01 it reported Xid 79 for
0000:03:00.0. Both AMD powerplay interfaces began returning 0xffffffff,
and the AMD audio functions could not enter D0. The host continued to answer
SSH. Later `nvidia-smi -L` could identify only GPU 0 and GPU 3; the
Orchestration status showed two NVIDIA GPUs missing since boot and no
containers serving. This cross-vendor, simultaneous device loss fits the
user-confirmed PSU shutoff. It does not establish why that PSU shut off.

The one-second Pi witness log is
`~/.local/state/llm_orchestration/amd_stress_20261201-2026-12-02.jsonl`;
a 14-row transition excerpt is committed as
`docs/amd_psu_fault_window_20261201.jsonl`.
The kernel log from 18:43 onward is saved on the Pi at
`~/.local/state/llm_orchestration/incidents/2026-12-01/amd-fault-current-boot-kernel.log`.
The dual-card endurance trial produced no completed round and must not be
scored. Test containers were stopped, and both Pi witness services were
stopped. The persistent service is disabled until the PSU is replaced.

The witness now marks out-of-range sensor readings or missing AMD IDs as
a fault and exits after writing the sample. The unit uses
`Restart=on-failure`, so such a clean fault stop does not loop and flood
the kernel log. After hardware repair and a verified reboot, start it with:

```bash
systemctl --user enable --now rig-amd-witness.service
```

Do not resume AMD stress tests against the current failed power setup.
