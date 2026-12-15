# Rig power profiles

`hw_power.py` is generic cap application code. Each rig chooses its own watts in
`brain/hw/power.json`, which the enabled `rig-power.service` applies as root
at boot. Caps reset on reboot at the driver level, so installing a profile
and enabling this service are both required. These files contain no secrets.

Start from `example.json`. `mixed-eight-card.json` is the measured policy for
the current eight-GPU rig: GTX 1060s 100 W, RTX 3090 Ti 350 W, both RX Vega
64s 180 W, and cards without a matching rule at their factory default.
The AMD choice comes from Benchmarking
`results/runtime_experiments/amd_power_cap_sweep_20261202/README.md`.
Copy a profile to the rig-local path and apply it:

```bash
install -m 644 power_profiles/mixed-eight-card.json ../../brain/hw/power.json
sudo systemctl enable --now rig-power.service
sudo systemctl restart rig-power.service
python3 hw_power.py show
systemctl status rig-power.service
```

Run these commands from `shared/scripts/rig/` on the GPU host. For a new rig,
copy `example.json` to a new named profile, edit it, install that profile,
and commit it if you want the settings versioned. `power.json` is the
installed local copy; update the versioned profile before reinstalling.
`python3 hw_power.py apply --dry-run` previews planned changes.

- `by_model` matches a substring of the NVIDIA card name. A number applies
  to every matching card; an object can choose watts by factory default
  wattage. `by_index` overrides one NVIDIA index, which can change after
  hardware moves.
- `by_amd_device` matches
  `vendor:device:subsystem_vendor:subsystem_device` as lowercase hexadecimal
  PCI IDs. This follows matching board types if bus addresses change.
  `by_amd_pci` targets one full PCI address and takes precedence.
- Values are watts. The script clamps them to reported device ranges and
  reads back AMD caps after writing. Unknown cards keep their factory cap.
  `hw_power.py show --json` reports detected devices, current values, and
  planned values.

The normal NVIDIA managed load path checks its selected caps before launch.
AMD managed admission is still under development; the boot service applies
AMD caps, but direct experimental Vulkan containers do not yet get a
per-launch cap check. The Pi crash witness independently monitors both Vegas.

For a temporary test, write the same keys to
`/run/rig/power_override.json` and restart `rig-power.service`. That file
disappears at reboot, restoring the installed policy.
