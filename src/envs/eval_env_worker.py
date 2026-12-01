"""Child process of envs.remote_env.RemoteDMControlEnv: builds DMControlEnv episodes and steps them.

    python src/envs/eval_env_worker.py <port> <authkey hex>

Started by the parent with subprocess (not multiprocessing): nothing of the parent is imported, and in particular no
CUDA context exists here; only dm_control_env.py is loaded (by path, without the envs package, which imports torch).
Rendering happens in this process, on the inherited MUJOCO_GL / MUJOCO_EGL_DEVICE_ID. The parent connects to a local
socket and sends (command, argument) pairs:

    ("make", kwargs)    a new DMControlEnv(**kwargs) (the previous one is closed)
    ("reset", seed)     env.reset(seed=seed)
    ("step", action)    env.step(action)
    ("close", None)     close the environment and exit

Every command is answered with ("ok", result) or ("error", traceback text).

Test hooks (environment variables, used only by tests/downstream/test_downstream_eval_resume.py):
    EVAL_ENV_WORKER_HANG_ONCE=<path>  the first worker that finds <path> missing creates it and hangs at its first step
    EVAL_ENV_WORKER_DIE_ONCE=<path>   the first worker that finds <path> missing creates it and exits abruptly (code 3)
                                      at its first step, without answering (a crashed or killed child)
    EVAL_ENV_WORKER_FAIL=<message>    every step raises RuntimeError(<message>)
"""
import importlib.util
import os
from multiprocessing.connection import Client
from pathlib import Path
import sys
import time
import traceback


def load_dm_control_env():
    path = Path(__file__).resolve().with_name("dm_control_env.py")
    spec = importlib.util.spec_from_file_location("eval_worker_dm_control_env", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DMControlEnv


def serve(conn) -> None:
    DMControlEnv = load_dm_control_env()
    env = None
    hang_path = os.environ.get("EVAL_ENV_WORKER_HANG_ONCE")
    die_path = os.environ.get("EVAL_ENV_WORKER_DIE_ONCE")
    fail = os.environ.get("EVAL_ENV_WORKER_FAIL")
    try:
        while True:
            command, argument = conn.recv()
            try:
                if command == "make":
                    if env is not None:
                        env.close()
                    env = DMControlEnv(**argument)
                    result = None
                elif command == "reset":
                    result = env.reset(seed=argument)
                elif command == "step":
                    if hang_path and not os.path.exists(hang_path):
                        Path(hang_path).touch()
                        while True:  # a stuck render, as on nano5
                            time.sleep(1)
                    if die_path and not os.path.exists(die_path):
                        Path(die_path).touch()
                        os._exit(3)  # no reply, no cleanup: the parent sees the socket close mid-call
                    if fail:
                        raise RuntimeError(fail)
                    result = env.step(argument)
                elif command == "close":
                    conn.send(("ok", None))
                    return
                else:
                    raise ValueError(f"unknown command {command!r}")
            except Exception:
                conn.send(("error", traceback.format_exc()))
            else:
                conn.send(("ok", result))
    finally:
        if env is not None:
            env.close()


def main() -> None:
    port, authkey = int(sys.argv[1]), bytes.fromhex(sys.argv[2])
    conn = Client(("127.0.0.1", port), authkey=authkey)
    try:
        serve(conn)
    except (EOFError, ConnectionError, BrokenPipeError):
        pass  # the parent went away
    finally:
        conn.close()


if __name__ == "__main__":
    main()
