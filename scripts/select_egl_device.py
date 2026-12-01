"""Pick the EGL device that renders on a given GPU, and check that it renders (control_downstream.sh preflight).

    python scripts/select_egl_device.py --gpu <GPU> --domain walker --task walk

<GPU> is the launcher's GPU value: an nvidia-smi index as this process sees the GPUs (a physical index on a plain
machine; under Slurm, an index within the job's allocation). The EGL device is chosen by GPU UUID, not by number:
EGL enumerates every GPU of the node in its own order, and under Slurm a job sees the node's GPUs as device files
while owning only one, so neither "EGL device <GPU>" nor "the first usable EGL device" is reliably the job's GPU.
On nano5 both left the first evaluation hanging on some nodes (pinned: then SIGABRT; unpinned: until the time limit).

The chosen device then renders a few frames of the domain in a child process with a time limit, so a node that
cannot render fails here, in about a minute, instead of at the first evaluation after reward-model training.

Prints the EGL device index on the last stdout line; diagnostics go to stderr. Exit codes: 0 selected and rendered,
2 no EGL device is the GPU (or the devices could not be listed), 3 the render check failed or timed out.
"""
import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List, Mapping, Optional

# Every EGL device with the UUID of its GPU (None when EGL gives it no CUDA device). Runs in a child process: EGL is
# loaded with PYOPENGL_PLATFORM=egl, and CUDA enumerates the GPUs this process can open, so the EGL -> CUDA ordinal
# -> UUID chain stays within one process's view of the devices.
LIST_PROBE = r"""
import ctypes, json, os
os.environ["PYOPENGL_PLATFORM"] = "egl"
from dm_control._render.pyopengl import egl_ext as EGL
devices = EGL.eglQueryDevicesEXT()
attrib = ctypes.CFUNCTYPE(EGL.EGLBoolean, EGL.EGLDeviceEXT, EGL.EGLint, ctypes.POINTER(ctypes.c_ssize_t))(
    EGL.eglGetProcAddress("eglQueryDeviceAttribEXT"))
cuda = ctypes.CDLL("libcuda.so.1")
cuda_ok = cuda.cuInit(0) == 0
out = []
for index, device in enumerate(devices):
    ordinal, uuid = ctypes.c_ssize_t(-1), None
    if cuda_ok and attrib(device, 0x323A, ctypes.byref(ordinal)) and ordinal.value >= 0:  # EGL_CUDA_DEVICE_NV
        dev, raw = ctypes.c_int(), (ctypes.c_ubyte * 16)()
        if cuda.cuDeviceGet(ctypes.byref(dev), int(ordinal.value)) == 0 and cuda.cuDeviceGetUuid(raw, dev) == 0:
            h = bytes(raw).hex()
            uuid = f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
    out.append(dict(index=index, uuid=uuid))
print(json.dumps(out))
"""

# Renders a few frames of the domain on MUJOCO_EGL_DEVICE_ID, as an evaluation does.
RENDER_PROBE = r"""
import sys, time
from dm_control import suite
domain, task = sys.argv[1], sys.argv[2]
env = suite.load(domain, task)
spec = env.action_spec()
env.reset()
start = time.time()
for _ in range(10):
    env.step(spec.minimum)
    env.physics.render(64, 64, camera_id=0)
print(f"rendered 10 frames in {time.time() - start:.2f} s")
"""


def gpu_uuid(gpu: str, nvidia_smi: List[Dict[str, str]]) -> Optional[str]:
    """UUID of the GPU with nvidia-smi index <gpu>, or None."""
    return next((row["uuid"] for row in nvidia_smi if row["index"] == gpu), None)


def pick_egl_device(devices: List[Dict], uuid: str) -> Optional[int]:
    """The EGL device index whose GPU has this UUID (the first, if EGL lists it more than once), or None."""
    return next((d["index"] for d in devices if d.get("uuid") == uuid), None)


def nvidia_smi_rows(timeout: float) -> List[Dict[str, str]]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=timeout, check=True).stdout
    return [dict(zip(("index", "uuid"), (x.strip() for x in line.split(",")))) for line in out.splitlines() if line]


def child_env(base: Mapping[str, str], **updates: Optional[str]) -> Dict[str, str]:
    env = dict(base)
    env["MUJOCO_GL"] = "egl"
    env["PYOPENGL_PLATFORM"] = "egl"
    for key, value in updates.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def list_egl_devices(timeout: float) -> List[Dict]:
    # Without CUDA_VISIBLE_DEVICES, so CUDA's ordinals match the GPUs EGL reports (the UUIDs are what is compared).
    out = subprocess.run([sys.executable, "-c", LIST_PROBE], capture_output=True, text=True, timeout=timeout,
                         env=child_env(os.environ, CUDA_VISIBLE_DEVICES=None, MUJOCO_EGL_DEVICE_ID=None), check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def render_check(index: int, gpu: str, domain: str, task: str, timeout: float) -> str:
    env = child_env(os.environ, MUJOCO_EGL_DEVICE_ID=str(index), CUDA_VISIBLE_DEVICES=gpu)
    out = subprocess.run([sys.executable, "-c", RENDER_PROBE, domain, task], capture_output=True, text=True,
                         timeout=timeout, env=env, check=True)
    return out.stdout.strip().splitlines()[-1]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu", required=True, help="nvidia-smi index of the GPU, as this process sees the GPUs")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per child process")
    args = parser.parse_args(argv)
    log = lambda message: print(message, file=sys.stderr, flush=True)  # noqa: E731

    try:
        rows = nvidia_smi_rows(args.timeout)
    except (OSError, subprocess.SubprocessError) as error:
        log(f"EGL device selection: nvidia-smi failed ({error})")
        return 2
    uuid = gpu_uuid(args.gpu, rows)
    if uuid is None:
        log(f"EGL device selection: no GPU with nvidia-smi index {args.gpu} (visible: {rows})")
        return 2
    try:
        devices = list_egl_devices(args.timeout)
    except subprocess.TimeoutExpired:
        log(f"EGL device selection: listing the EGL devices timed out after {args.timeout:.0f} s")
        return 2
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError) as error:
        detail = getattr(error, "stderr", "") or ""
        log(f"EGL device selection: listing the EGL devices failed ({error}) {detail.strip()[-2000:]}")
        return 2
    index = pick_egl_device(devices, uuid)
    if index is None:
        log(f"EGL device selection: no EGL device is GPU {args.gpu} ({uuid}); EGL devices: {devices}")
        return 2
    log(f"EGL device selection: GPU {args.gpu} ({uuid}) is EGL device {index} of {len(devices)}")
    try:
        result = render_check(index, args.gpu, args.domain, args.task, args.timeout)
    except subprocess.TimeoutExpired:
        log(f"EGL render check: {args.domain}/{args.task} on EGL device {index} hung for {args.timeout:.0f} s; "
            "this node cannot render on this GPU")
        return 3
    except (OSError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", "") or ""
        log(f"EGL render check: {args.domain}/{args.task} on EGL device {index} failed ({error}) "
            f"{detail.strip()[-2000:]}")
        return 3
    log(f"EGL render check: {result} on EGL device {index}")
    print(index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
