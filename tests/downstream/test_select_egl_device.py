"""scripts/select_egl_device.py: the EGL device is chosen by GPU UUID and checked by rendering (child processes faked)."""
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("select_egl_device", ROOT / "scripts/select_egl_device.py")
select = importlib.util.module_from_spec(spec)
spec.loader.exec_module(select)

JOB_GPU = "GPU-02e32d6f-42d4-41e6-e7d6-2ca477940874"
# A Slurm job: nvidia-smi shows only the job's GPU, as index 0; EGL lists all 8 GPUs of the node, the job's as device 4.
NVIDIA_SMI = [dict(index="0", uuid=JOB_GPU)]
EGL_DEVICES = [dict(index=i, uuid=None) for i in range(8)]
EGL_DEVICES[4]["uuid"] = JOB_GPU


def fake(monkeypatch, rows=NVIDIA_SMI, devices=EGL_DEVICES, render="rendered 10 frames in 0.05 s"):
    calls = []
    monkeypatch.setattr(select, "nvidia_smi_rows", lambda timeout: rows)

    def list_egl(timeout):
        if isinstance(devices, BaseException):
            raise devices
        return devices

    def render_check(index, gpu, domain, task, timeout):
        calls.append((index, gpu, domain, task))
        if isinstance(render, BaseException):
            raise render
        return render
    monkeypatch.setattr(select, "list_egl_devices", list_egl)
    monkeypatch.setattr(select, "render_check", render_check)
    return calls


def test_the_egl_device_is_the_one_with_the_gpus_uuid_not_the_gpus_number(monkeypatch, capsys):
    calls = fake(monkeypatch)
    assert select.main(["--gpu", "0", "--domain", "walker", "--task", "walk"]) == 0
    out, err = capsys.readouterr()
    assert out.strip().splitlines()[-1] == "4"  # not EGL device 0, and not EGL's first usable device
    assert calls == [(4, "0", "walker", "walk")]  # rendered on the chosen device before anything is trained
    assert f"GPU 0 ({JOB_GPU}) is EGL device 4 of 8" in err


def test_a_plain_machine_maps_the_physical_index_through_its_uuid(monkeypatch, capsys):
    rows = [dict(index="0", uuid="GPU-a"), dict(index="1", uuid="GPU-b")]
    calls = fake(monkeypatch, rows=rows, devices=[dict(index=0, uuid="GPU-b"), dict(index=1, uuid="GPU-a")])
    assert select.main(["--gpu", "1", "--domain", "hopper", "--task", "hop"]) == 0
    assert capsys.readouterr().out.strip() == "0" and calls == [(0, "1", "hopper", "hop")]


def test_no_matching_gpu_or_egl_device_refuses_before_rendering(monkeypatch, capsys):
    calls = fake(monkeypatch, devices=[dict(index=i, uuid=None) for i in range(8)])
    assert select.main(["--gpu", "0", "--domain", "walker", "--task", "walk"]) == 2
    assert "no EGL device is GPU 0" in capsys.readouterr().err and calls == []
    calls = fake(monkeypatch)
    assert select.main(["--gpu", "3", "--domain", "walker", "--task", "walk"]) == 2
    assert "no GPU with nvidia-smi index 3" in capsys.readouterr().err and calls == []
    fake(monkeypatch, devices=subprocess.TimeoutExpired("python", 120))
    assert select.main(["--gpu", "0", "--domain", "walker", "--task", "walk"]) == 2
    assert "timed out" in capsys.readouterr().err


def test_a_render_that_hangs_or_fails_stops_the_launch_within_the_time_limit(monkeypatch, capsys):
    fake(monkeypatch, render=subprocess.TimeoutExpired("python", 120))
    assert select.main(["--gpu", "0", "--domain", "walker", "--task", "walk"]) == 3
    out, err = capsys.readouterr()
    assert out == "" and "hung for 120 s" in err
    fake(monkeypatch, render=subprocess.CalledProcessError(-6, "python", stderr="EGL_BAD_ACCESS"))
    assert select.main(["--gpu", "0", "--domain", "walker", "--task", "walk"]) == 3
    out, err = capsys.readouterr()
    assert out == "" and "EGL_BAD_ACCESS" in err


@pytest.mark.parametrize("devices, uuid, expected", [
    ([dict(index=0, uuid="GPU-a"), dict(index=1, uuid="GPU-a")], "GPU-a", 0),  # listed twice: the first
    ([dict(index=0, uuid=None)], "GPU-a", None),
    ([], "GPU-a", None),
])
def test_pick_egl_device(devices, uuid, expected):
    assert select.pick_egl_device(devices, uuid) == expected


def test_children_run_with_egl_and_the_right_device_variables(monkeypatch):
    seen = []

    def run(cmd, **kwargs):
        seen.append(kwargs["env"])
        stdout = "rendered 10 frames\n" if "walker" in cmd else '[{"index": 0, "uuid": "GPU-a"}]\n'
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    monkeypatch.setattr(select.subprocess, "run", run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "7")
    select.list_egl_devices(5)
    select.render_check(3, "2", "walker", "walk", 5)
    listing, render = seen
    # Listing: all GPUs this process can open (no CUDA_VISIBLE_DEVICES), no pinned EGL device.
    assert "CUDA_VISIBLE_DEVICES" not in listing and "MUJOCO_EGL_DEVICE_ID" not in listing
    # Render check: the chosen EGL device and the run's own CUDA device, as in training.
    assert (render["MUJOCO_EGL_DEVICE_ID"], render["CUDA_VISIBLE_DEVICES"], render["MUJOCO_GL"]) == ("3", "2", "egl")
