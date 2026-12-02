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
second incident below. It was disabled and stopped until the PSU replacement on 2026-12-02.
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
stopped. The persistent service was disabled until the PSU was replaced on 2026-12-02.

The witness now marks out-of-range sensor readings or missing AMD IDs as
a fault and exits after writing the sample. The unit uses
`Restart=on-failure`, so such a clean fault stop does not loop and flood
the kernel log. After hardware repair and a verified reboot, start it with:

```bash
systemctl --user enable --now rig-amd-witness.service
```

The warning above applied to the failed two-PSU setup; replacement and resumed tests are documented below.

## Replacement and resumed testing (2026-12-02)

The user replaced the two-PSU arrangement with one 1600 W PSU and rebooted the rig. PCIe and driver inventory now show six NVIDIA cards (including two additional GTX 1060 6GB cards at 15:00.0 and 16:00.0) and both RX Vega 64s at 0b:00.0 and 13:00.0. The managed NVIDIA guard reported OK; both AMD cards had valid idle power and temperature. The Pi `rig-amd-witness.service` was enabled and restarted. During the subsequent AMD power-cap tests, 95 Pi witness samples remained reachable with neither missing AMD IDs nor sensor faults. All six NVIDIA cards remained visible after the tests. Test containers were removed.

Both Vegas expose writable `/sys/bus/pci/devices/<PCI>/hwmon/hwmon*/power1_cap` in microwatts, with `power1_cap_default` and `power1_cap_max` of 220000000. Root wrote and verified 180 and 140 W caps on each card; all caps were restored to 220 W afterward. The setting is driver PPT, not a whole-system wattage limit. The 180 W setting preserved roughly 98% of Qwen3 8B decode speed on both cards while reducing measured GPU power by about 18%. See Benchmarking's `results/runtime_experiments/amd_power_cap_sweep_20261202/README.md` and 16 run receipts. A managed AMD adapter should own cap selection, validation, application and restoration; Benchmarking records cap and observed power only.

The cards share PCI device/subsystem/revision IDs, VBIOS version, 64 active compute units, identical power-play table hash, and 8 GB VRAM. Yet Qwen3 8B decoded at about 39.2 tok/s on 0b:00.0 versus 49.2 tok/s on 13:00.0 at 220 W. During the same simultaneous run, the slower card peaked at 71 C edge / 90 C hotspot / 82 C memory and averaged 1525 MHz core; the faster peaked at 66 / 89 / 75 C and averaged 1458 MHz. Thus the warmer card was slower despite a higher core clock. Its PCIe upstream root path remained Gen 1 x1 during inference, versus Gen 2 x1 for the faster card; both GPU-facing links were Gen 3 x16. This is a possible riser/topology contribution, not a proven cause. A powered-off inspection of the slow card's fan, heatsink, seating, and riser followed by a repeated benchmark or physical swap would distinguish these causes better. There were no current-boot AER journal lines.

These were short tests; no long endurance test has passed on the replacement PSU yet.
