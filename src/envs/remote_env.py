"""DMControlEnv episodes in a child process, with a time limit on every call (evaluation rendering).

Why: on nano5 (Slurm, H100) the first evaluation of a downstream run sometimes hung for good in its first render,
spinning in the NVIDIA EGL driver, while fresh processes rendered on the same GPU at once (with or without CUDA work),
and the cause inside the long-running training process could not be traced (no ptrace on the cluster). Rendering in a
fresh process that never touches CUDA is the configuration that always worked; a call that still takes longer than
the time limit kills the child, and the caller replays the episode in a new one (same seed, same deterministic
actions, same result).

The child is envs/eval_env_worker.py, started with subprocess and reached over a local socket with an authkey; it
inherits the environment (MUJOCO_GL, MUJOCO_EGL_DEVICE_ID, CUDA_VISIBLE_DEVICES) and loads only dm_control_env.py.
"""
from __future__ import annotations

from multiprocessing.connection import Listener
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
from typing import Any, Dict, Optional

import numpy as np

WORKER = Path(__file__).resolve().with_name("eval_env_worker.py")


class EnvProcessLost(RuntimeError):
    """The child is gone (hung and killed, or died by itself); the episode can be replayed in a new one."""


class EnvCallTimeout(EnvProcessLost):
    """A call to the child took longer than the time limit; the child was killed."""


class EnvProcessDied(EnvProcessLost):
    """The child ended during a call (crashed or was killed from outside, e.g. a signal or the memory limit)."""


def describe_exit(code: Optional[int]) -> str:
    if code is None:
        return "still running"
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exit code {code}"


class EnvProcess:
    """One child process serving DMControlEnv episodes (make / reset / step), each call within `timeout` seconds."""

    def __init__(self, timeout: float) -> None:
        self.timeout = float(timeout)
        authkey = secrets.token_bytes(16)
        self._listener = Listener(("127.0.0.1", 0), authkey=authkey)
        port = self._listener.address[1]
        self._process = subprocess.Popen([sys.executable, str(WORKER), str(port), authkey.hex()])
        self._conn = None
        try:
            # The child connects once it has started; accept() blocks, so wait for it in a thread with the time limit.
            accepted: Dict[str, Any] = {}

            def accept() -> None:
                try:
                    accepted["conn"] = self._listener.accept()
                except Exception as error:  # noqa: BLE001 (reported below)
                    accepted["error"] = error
            thread = threading.Thread(target=accept, daemon=True)
            thread.start()
            thread.join(self.timeout)
            if "conn" not in accepted:
                raise EnvCallTimeout(f"evaluation environment process did not start within {self.timeout:.0f} s "
                                     f"({accepted.get('error', 'no connection')})")
            self._conn = accepted["conn"]
        except BaseException:
            self.kill()
            raise

    def call(self, command: str, argument: Any = None, what: Optional[str] = None) -> Any:
        what = what or command
        try:
            self._conn.send((command, argument))
            if not self._conn.poll(self.timeout):
                self.kill()
                raise EnvCallTimeout(f"evaluation environment: {what} took longer than {self.timeout:.0f} s "
                                     "(child process killed)")
            status, value = self._conn.recv()
        except (EOFError, ConnectionError, BrokenPipeError, OSError) as error:
            try:  # the socket closes as the child dies; give the system a moment to report how it ended
                code = self._process.wait(5)
            except subprocess.TimeoutExpired:
                code = None
            self.kill()
            raise EnvProcessDied(f"evaluation environment process ended during {what} "
                                 f"({describe_exit(code)})") from error
        if status == "error":
            raise RuntimeError(f"evaluation environment: {what} failed in the child process:\n{value}")
        return value

    def make(self, **kwargs: Any) -> None:
        self.call("make", kwargs, what=f"building {kwargs.get('domain_name')}/{kwargs.get('task_names')}")

    def reset(self, seed: int):
        return self.call("reset", int(seed), what=f"reset (seed {seed})")

    def step(self, action: np.ndarray):
        return self.call("step", np.asarray(action))

    def close(self) -> None:
        """Ask the child to exit; kill it if it does not within a few seconds."""
        if self._conn is not None and self._process.poll() is None:
            try:
                self._conn.send(("close", None))
                if self._conn.poll(10):
                    self._conn.recv()
            except (EOFError, ConnectionError, BrokenPipeError, OSError):
                pass
        try:
            self._process.wait(10)
        except subprocess.TimeoutExpired:
            pass
        self.kill()

    def kill(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        for closer in (self._conn, self._listener):
            if closer is not None:
                try:
                    closer.close()
                except OSError:
                    pass

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def alive(self) -> bool:
        return self._process.poll() is None
