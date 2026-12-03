"""Orchestration-owned accelerator sensor parsing contracts."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import accelerator_telemetry

def test_amd_telemetry_uses_hwmon_temperature_labels(tmp_path):
    device = tmp_path / "renderD134" / "device"
    sensor = device / "hwmon" / "hwmon6"
    sensor.mkdir(parents=True)
    (device / "vendor").write_text("0x1002")
    (device / "gpu_busy_percent").write_text("96")
    (sensor / "power1_input").write_text("178000000")
    (sensor / "power1_cap").write_text("180000000")
    for number, label, value in ((1, "edge", 56000), (2, "junction", 80000),
                                  (3, "mem", 75000)):
        (sensor / f"temp{number}_label").write_text(label)
        (sensor / f"temp{number}_input").write_text(str(value))
    (device / "pp_dpm_sclk").write_text("0: 852Mhz\n1: 1536Mhz *\n")
    (device / "pp_dpm_mclk").write_text("0: 167Mhz\n1: 945Mhz *\n")
    result = accelerator_telemetry.amd(tmp_path)[0]
    assert result["temperature_c"] == 56
    assert result["temperatures_c"] == {"edge": 56, "junction": 80, "mem": 75}
    assert result["power_cap_w"] == 180
    assert result["clock_mhz"] == 1536
    assert result["memory_clock_mhz"] == 945


def test_nvidia_telemetry_records_applied_power_limit(monkeypatch):
    from types import SimpleNamespace
    row = "2,GPU-example,00000000:0D:00.0,115.7,150.0,54,81,1800,4700,8192"
    monkeypatch.setattr(accelerator_telemetry.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(stdout=row, stderr="", returncode=0))
    result = accelerator_telemetry.nvidia()[0]
    assert result["id"] == "nvidia:GPU-example"
    assert result["power_w"] == 115.7
    assert result["power_cap_w"] == 150
