"""DAS-TensegrityOS Local-to-Colab Hybrid Compute Orchestrator (CLI + Python SDK).

Wraps Google's official `google-colab-cli` (`colab` / `~/.local/bin/colab.exe`) into a
high-reliability local developer & agent SDK + CLI so local Windows/Linux/macOS machines
can seamlessly rent Colab Cloud GPUs/TPUs (`H100`, `A100`, `L4`, `G4`, `T4`, `V6E1`),
mirror local workspaces (`.tar.gz` zero-friction sync), upload dataset slices, execute
long-running Python/Rust/Lean4 jobs with `--timeout 0`, pull back JSON/checkpoint/notebook
artifacts, and automatically release cloud VMs so compute units are never leaked.

Usage Examples (Local CLI):
    python python/colab_hybrid_client.py status
    python python/colab_hybrid_client.py provision -s das-cloud --tiers A100,L4,T4 --high-mem
    python python/colab_hybrid_client.py sync -s das-cloud --src . --remote-dir /content/das-tensegrity-os
    python python/colab_hybrid_client.py exec -s das-cloud --script scripts/cloud_job.py
    python python/colab_hybrid_client.py pull -s das-cloud --remote /content/out.json --local ./results/
    python python/colab_hybrid_client.py stop -s das-cloud
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


def discover_colab_binary() -> str:
    """Finds official `google-colab-cli` executable across PATH and `~/.local/bin`."""
    if os.environ.get("COLAB_CLI_BIN"):
        return os.environ["COLAB_CLI_BIN"]
    on_path = shutil.which("colab")
    if on_path:
        return on_path
    for cand in (
        Path.home() / ".local" / "bin" / "colab.exe",
        Path.home() / ".local" / "bin" / "colab",
    ):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(
        "Official `colab` CLI not found. Install via `uv tool install google-colab-cli`."
    )


def discover_colab_python() -> str:
    """Finds the isolated Python interpreter hosting `colab_cli` (installed via `uv tool`)."""
    if os.environ.get("COLAB_CLI_PYTHON"):
        return os.environ["COLAB_CLI_PYTHON"]
    candidates = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(Path(appdata) / "uv" / "tools" / "google-colab-cli" / "Scripts" / "python.exe")
    candidates.extend([
        Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python",
        Path.home() / "Library" / "Application Support" / "uv" / "tools" / "google-colab-cli" / "bin" / "python",
    ])
    for c in candidates:
        if c.exists():
            return str(c)
    return sys.executable


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class ColabHybridClient:
    """Programmatic Python API over official `google-colab-cli`."""

    DEFAULT_IGNORE_DIRS = {
        ".git", ".lake", "target", "__pycache__", ".pytest_cache", "checkpoints", ".venv", "node_modules"
    }
    DEFAULT_IGNORE_EXTS = {".pt", ".tensegrity", ".gguf", ".safetensors", ".u16", ".u8", ".parquet"}

    def __init__(self, colab_bin: Optional[str] = None, auth_mode: Optional[str] = None):
        self.colab_bin = colab_bin or discover_colab_binary()
        self.auth_mode = auth_mode  # None uses CLI default, or "oauth2" / "adc"

    def _base_cmd(self) -> List[str]:
        cmd = [self.colab_bin]
        if self.auth_mode:
            cmd.extend(["--auth", self.auth_mode])
        return cmd

    def run_raw(
        self,
        args: Sequence[str],
        stdin_text: Optional[str] = None,
        timeout: Optional[int] = None,
        check: bool = True,
        stream: bool = False,
        extra_env: Optional[dict] = None,
    ) -> CommandResult:
        cmd = self._base_cmd() + list(args)
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        if stream and stdin_text is None:
            proc = subprocess.run(cmd, timeout=timeout, env=env)
            if check and proc.returncode != 0:
                raise RuntimeError(f"Colab CLI exited with {proc.returncode}: {' '.join(args)}")
            return CommandResult(proc.returncode, "", "")
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            env=env,
        )
        res = CommandResult(proc.returncode, proc.stdout, proc.stderr)
        if check and res.returncode != 0:
            raise RuntimeError(
                f"Colab CLI failed (exit={res.returncode}): {' '.join(args)}\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return res

    # ------------------------------------------------------------------
    # Account & Session Lifecycle
    # ------------------------------------------------------------------
    def usage(self) -> str:
        return self.run_raw(["usage"]).stdout.strip()

    def sessions(self) -> str:
        return self.run_raw(["sessions"]).stdout.strip()

    def status(self, session: Optional[str] = None) -> str:
        args = ["status"]
        if session:
            args.extend(["-s", session])
        return self.run_raw(args, check=False).stdout.strip()

    def url(self, session: str, open_browser: bool = False) -> str:
        args = ["url", "-s", session]
        if open_browser:
            args.append("--open")
        return self.run_raw(args).stdout.strip()

    def ls(self, session: str, remote_path: Optional[str] = None) -> List[str]:
        args = ["ls", "-s", session]
        if remote_path:
            args.append(remote_path)
        out = self.run_raw(args).stdout
        return [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.strip().startswith("[colab]")]

    def provision_with_fallback(
        self,
        session: str,
        gpu_tiers: Sequence[str] = ("A100", "L4", "G4", "T4"),
        high_mem: bool = True,
        alloc_timeout_sec: int = 45,
    ) -> str:
        """Attempts to allocate the highest-tier GPU available on the user's account,
        automatically cascading down `gpu_tiers` if a region/tier is out of capacity or times out.
        Uses official `COLAB_CLI_ASSIGN_RETRIES` / `COLAB_CLI_RETRY_BACKOFF` env knobs for fast cascade.
        Returns the allocated GPU tier name (or 'CPU' if all GPUs unavailable).
        """
        fast_env = {
            "COLAB_CLI_ASSIGN_RETRIES": "0",
            "COLAB_CLI_RETRY_BACKOFF": "1",
            "COLAB_CLI_REQUEST_TIMEOUT": "35",
        }
        for tier in gpu_tiers:
            args = ["new", "-s", session, "--gpu", tier]
            if high_mem and tier.upper() not in ("L4",):
                args.append("--high-mem")
            try:
                res = self.run_raw(args, check=False, timeout=alloc_timeout_sec, extra_env=fast_env)
                if res.returncode == 0:
                    return tier
            except subprocess.TimeoutExpired:
                pass
            # If High-RAM shape failed or timed out for that tier, retry standard RAM shape on same tier
            if high_mem and tier.upper() not in ("L4",):
                try:
                    res_std = self.run_raw(
                        ["new", "-s", session, "--gpu", tier],
                        check=False,
                        timeout=alloc_timeout_sec,
                        extra_env=fast_env,
                    )
                    if res_std.returncode == 0:
                        return f"{tier}-Standard"
                except subprocess.TimeoutExpired:
                    pass
        # Final fallback to CPU
        self.run_raw(["new", "-s", session], check=True, timeout=alloc_timeout_sec, extra_env=fast_env)
        return "CPU"

    def stop(self, session: str) -> str:
        res = self.run_raw(["stop", "-s", session], check=False, timeout=60)
        return (res.stdout + "\n" + res.stderr).strip()

    def adopt_session(
        self,
        alias: str,
        prefer_gpu: bool = True,
        endpoint: Optional[str] = None,
    ) -> dict:
        """Adopts an already-running Colab server assignment (e.g. a GPU session opened in the
        Colab Web UI or VS Code `Google.colab` extension) into `colab-cli`'s local state under
        `alias`, enabling `upload`, `download`, `ls`, `exec`, `ssh`, and `stop` against it!
        Never prints or exposes any proxy token.
        """
        py = discover_colab_python()
        helper = (
            "import json, sys\n"
            "from colab_cli.common import state\n"
            "from colab_cli.state import SessionState\n"
            "alias, prefer_gpu, target_ep = sys.argv[1], sys.argv[2] == '1', sys.argv[3]\n"
            "items = state.client.list_assignments()\n"
            "if not items:\n"
            "    raise SystemExit('NO_ACTIVE_ASSIGNMENTS')\n"
            "rank = {'H100': 6, 'A100': 5, 'L4': 4, 'G4': 3, 'T4': 2, 'V6E1': 4, 'V5E1': 3}\n"
            "if target_ep:\n"
            "    matches = [a for a in items if a.endpoint == target_ep]\n"
            "    if not matches:\n"
            "        raise SystemExit(f'ENDPOINT_NOT_FOUND:{target_ep}')\n"
            "    chosen = matches[0]\n"
            "elif prefer_gpu:\n"
            "    chosen = sorted(items, key=lambda a: rank.get(str(a.accelerator.value).upper(), 0), reverse=True)[0]\n"
            "else:\n"
            "    chosen = items[0]\n"
            "info = chosen.runtime_proxy_info\n"
            "s = SessionState(\n"
            "    name=alias,\n"
            "    token=info.token,\n"
            "    url=info.url,\n"
            "    endpoint=chosen.endpoint,\n"
            "    token_expires_at=info.expires_at(),\n"
            "    variant=str(chosen.variant.value),\n"
            "    accelerator=str(chosen.accelerator.value),\n"
            "    machine_shape=str(chosen.machine_shape.name),\n"
            ")\n"
            "state.store.add(s)\n"
            "print(json.dumps({\n"
            "    'adopted_session': alias,\n"
            "    'endpoint': chosen.endpoint,\n"
            "    'accelerator': str(chosen.accelerator.value),\n"
            "    'variant': str(chosen.variant.value),\n"
            "    'shape': str(chosen.machine_shape.name),\n"
            "}))\n"
        )
        proc = subprocess.run(
            [py, "-c", helper, alias, "1" if prefer_gpu else "0", endpoint or ""],
            text=True,
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"adopt_session failed: {proc.stderr or proc.stdout}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def stop_all_sessions(self) -> dict:
        """Unassigns EVERY active Colab runtime on the account (including `[?]` orphan web sessions)
        so compute units are 100% conserved (`Usage rate: 0.00/hr`).
        """
        py = discover_colab_python()
        helper = (
            "import json\n"
            "from colab_cli.common import state\n"
            "items = state.client.list_assignments()\n"
            "stopped = []\n"
            "for a in items:\n"
            "    state.client.unassign(a.endpoint)\n"
            "    stopped.append({'endpoint': a.endpoint, 'accelerator': str(a.accelerator.value)})\n"
            "print(json.dumps({'unassigned_count': len(stopped), 'stopped': stopped}))\n"
        )
        proc = subprocess.run([py, "-c", helper], text=True, capture_output=True, timeout=90)
        if proc.returncode != 0:
            raise RuntimeError(f"stop_all_sessions failed: {proc.stderr or proc.stdout}")
        # Trigger `colab sessions` to auto-prune any stale local state entries
        self.sessions()
        return json.loads(proc.stdout.strip().splitlines()[-1])

    @contextmanager
    def managed_session(
        self,
        session: str,
        gpu_tiers: Sequence[str] = ("A100", "L4", "T4"),
        high_mem: bool = True,
        auto_stop: bool = True,
    ):
        """Context manager guaranteeing `colab stop` teardown on exit so compute units never leak."""
        allocated = self.provision_with_fallback(session, gpu_tiers=gpu_tiers, high_mem=high_mem)
        try:
            yield allocated
        finally:
            if auto_stop:
                self.stop(session)

    # ------------------------------------------------------------------
    # Workspace Sync, File Transfer & Remote Execution
    # ------------------------------------------------------------------
    def upload_file(self, session: str, local_path: Path | str, remote_path: str) -> None:
        self.run_raw(["upload", "-s", session, str(local_path), remote_path], timeout=600)

    def download_file(self, session: str, remote_path: str, local_path: Path | str) -> None:
        lp = Path(local_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        self.run_raw(["download", "-s", session, remote_path, str(lp)], timeout=600)

    def sync_directory(
        self,
        session: str,
        local_dir: Path | str,
        remote_dir: str,
        extra_ignore_dirs: Iterable[str] = (),
    ) -> dict:
        """Bundles `local_dir` (skipping `.git`, `.lake`, `target`, huge checkpoints) into a
        compact `.tar.gz`, uploads it in a single transaction, and extracts into `remote_dir`.
        Solves the missing local-workspace mirror in remote Colab kernels!
        """
        src = Path(local_dir).resolve()
        ignore_dirs = set(self.DEFAULT_IGNORE_DIRS) | set(extra_ignore_dirs)
        files_added = 0

        with tempfile.TemporaryDirectory() as td:
            tar_path = Path(td) / "workspace_sync.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                for root, dirs, files in os.walk(src):
                    dirs[:] = [d for d in dirs if d not in ignore_dirs]
                    for fn in files:
                        fp = Path(root) / fn
                        if fp.suffix.lower() in self.DEFAULT_IGNORE_EXTS:
                            continue
                        rel = fp.relative_to(src).as_posix()
                        tf.add(fp, arcname=rel)
                        files_added += 1
            tar_bytes = tar_path.stat().st_size
            remote_tar = "/content/_workspace_sync.tar.gz"
            self.upload_file(session, tar_path, remote_tar)

        unpack_code = (
            f"import os, tarfile, shutil\n"
            f"os.makedirs({remote_dir!r}, exist_ok=True)\n"
            f"with tarfile.open('/content/_workspace_sync.tar.gz', 'r:gz') as tf:\n"
            f"    tf.extractall({remote_dir!r})\n"
            f"os.remove('/content/_workspace_sync.tar.gz')\n"
            f"print('SYNCED_OK:', {remote_dir!r}, len(os.listdir({remote_dir!r})))\n"
        )
        out = self.exec_code(session, unpack_code)
        return {"files_synced": files_added, "archive_bytes": tar_bytes, "remote_ack": out.strip()}

    def upload_token_slice(
        self,
        session: str,
        local_u16_path: Path | str,
        remote_path: str,
        max_tokens: int = 8_388_608,
    ) -> int:
        """Uploads a compact prefix slice (e.g. 8.39M tokens = 16 MiB) of a huge local `.u16`
        memmap corpus so large-scale cloud GPU experiments start in seconds.
        """
        p = Path(local_u16_path)
        max_bytes = max_tokens * 2
        raw = p.read_bytes()[:max_bytes]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / p.name
            tmp.write_bytes(raw)
            self.upload_file(session, tmp, remote_path)
        return len(raw) // 2

    def exec_code(
        self,
        session: str,
        code: str,
        idle_timeout_sec: float = 0.0,
        env_vars: Optional[dict] = None,
    ) -> str:
        args = ["exec", "-s", session, "--timeout", str(idle_timeout_sec)]
        if env_vars:
            for k, v in env_vars.items():
                args.extend(["--env", f"{k}={v}"])
        return self.run_raw(args, stdin_text=code).stdout

    def exec_file(
        self,
        session: str,
        script_or_notebook: Path | str,
        idle_timeout_sec: float = 0.0,
        env_vars: Optional[dict] = None,
        stream: bool = True,
    ) -> str:
        args = ["exec", "-s", session, "-f", str(script_or_notebook), "--timeout", str(idle_timeout_sec)]
        if env_vars:
            for k, v in env_vars.items():
                args.extend(["--env", f"{k}={v}"])
        return self.run_raw(args, stream=stream).stdout

    def export_session_notebook(self, session: str, out_ipynb: Path | str) -> None:
        out_p = Path(out_ipynb)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        self.run_raw(["log", "-s", session, "-o", str(out_p)])

    def run_ephemeral(self, script_path: Path | str, gpu: str = "L4", keep: bool = False) -> str:
        """One-shot `colab run --gpu <tier> <script.py>`: rents VM, executes, and releases VM."""
        args = ["run", "--gpu", gpu]
        if keep:
            args.append("--keep")
        args.append(str(script_path))
        return self.run_raw(args, stream=True).stdout

    def stage_experiment_bundle(
        self,
        session: str,
        local_dir: Path | str,
        remote_dir: str,
        entry_script_rel: str,
        extra_blobs: Optional[List[tuple[str, bytes]]] = None,
    ) -> dict:
        """Proxy-safe HTTPS REST staging: packs `local_dir` plus optional binary dataset slices
        (`extra_blobs`: list of `(tar_arcname_under_content, raw_bytes)`) into a single `.tar.gz`,
        uploads `/content/_staged_bundle.tar.gz` and `/content/run_staged_bundle.py` over pure HTTPS
        REST (`colab upload`), and returns the `colab url -s <session>` attachment URL so either
        `colab exec` OR an attached Colab browser UI can trigger `!python3 -u /content/run_staged_bundle.py`.
        """
        src = Path(local_dir).resolve()
        rel_root = remote_dir.lstrip("/")  # e.g. "content/das-tensegrity-os"
        if rel_root.startswith("content/"):
            rel_root = rel_root[len("content/") :]
        files_added = 0

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tar_path = td_p / "_staged_bundle.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                for root, dirs, files in os.walk(src):
                    dirs[:] = [d for d in dirs if d not in self.DEFAULT_IGNORE_DIRS]
                    for fn in files:
                        fp = Path(root) / fn
                        if fp.suffix.lower() in self.DEFAULT_IGNORE_EXTS:
                            continue
                        rel = f"{rel_root}/{fp.relative_to(src).as_posix()}"
                        tf.add(fp, arcname=rel)
                        files_added += 1
                for arcname, raw in extra_blobs or ():
                    clean_arc = arcname.lstrip("/")
                    if clean_arc.startswith("content/"):
                        clean_arc = clean_arc[len("content/") :]
                    ti = tarfile.TarInfo(name=clean_arc)
                    ti.size = len(raw)
                    tf.addfile(ti, io.BytesIO(raw))
                    files_added += 1

            tar_bytes = tar_path.stat().st_size
            runner_path = td_p / "run_staged_bundle.py"
            entry_abs = f"{remote_dir.rstrip('/')}/{entry_script_rel.lstrip('/')}"
            runner_code = (
                "import os, runpy, sys, tarfile\n"
                "print('[StagedBundle] Extracting /content/_staged_bundle.tar.gz into /content ...', flush=True)\n"
                "with tarfile.open('/content/_staged_bundle.tar.gz', 'r:gz') as tf:\n"
                "    tf.extractall('/content')\n"
                f"print('[StagedBundle] Launching {entry_abs} ...', flush=True)\n"
                f"sys.argv = [{entry_abs!r}]\n"
                f"runpy.run_path({entry_abs!r}, run_name='__main__')\n"
            )
            runner_path.write_text(runner_code, encoding="utf-8")

            self.upload_file(session, tar_path, "/content/_staged_bundle.tar.gz")
            self.upload_file(session, runner_path, "/content/run_staged_bundle.py")

        return {
            "session": session,
            "files_bundled": files_added,
            "bundle_bytes": tar_bytes,
            "remote_runner": "/content/run_staged_bundle.py",
            "browser_attach_url": self.url(session),
            "remote_ls": self.ls(session),
        }


# ==============================================================================
# CLI Entrypoint (`python python/colab_hybrid_client.py ...`)
# ==============================================================================
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAS-TensegrityOS Local-to-Colab Hybrid CLI & SDK")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show Colab compute-unit balance and all active sessions")

    p_new = sub.add_parser("provision", help="Provision a Colab GPU session with automatic tier fallback")
    p_new.add_argument("-s", "--session", required=True)
    p_new.add_argument("--tiers", default="A100,L4,G4,T4", help="Comma-separated GPU fallback order")
    p_new.add_argument("--no-high-mem", action="store_true")

    p_url = sub.add_parser("url", help="Print (or open) browser URL attaching directly to an existing CLI session")
    p_url.add_argument("-s", "--session", required=True)
    p_url.add_argument("--open", action="store_true")

    p_ls = sub.add_parser("ls", help="List files on remote Colab session over pure HTTPS REST")
    p_ls.add_argument("-s", "--session", required=True)
    p_ls.add_argument("--path", default=None)

    p_sync = sub.add_parser("sync", help="Mirror local workspace directory to Colab `/content/...`")
    p_sync.add_argument("-s", "--session", required=True)
    p_sync.add_argument("--src", default=".")
    p_sync.add_argument("--remote-dir", default="/content/das-tensegrity-os")

    p_stage = sub.add_parser("stage-bundle", help="Proxy-safe HTTPS REST bundle upload + browser attach URL")
    p_stage.add_argument("-s", "--session", required=True)
    p_stage.add_argument("--src", default=".")
    p_stage.add_argument("--remote-dir", default="/content/das-tensegrity-os")
    p_stage.add_argument("--entry", default="scripts/remote_colab_scale_payload.py")

    p_exec = sub.add_parser("exec", help="Execute inline Python code or a local `.py`/`.ipynb` on Colab")
    p_exec.add_argument("-s", "--session", required=True)
    p_exec.add_argument("-f", "--file", help="Local script or notebook file")
    p_exec.add_argument("-c", "--code", help="Inline Python/IPython code string")

    p_run = sub.add_parser("run-ephemeral", help="One-shot `colab run`: rent GPU, execute script, release VM")
    p_run.add_argument("-f", "--file", required=True)
    p_run.add_argument("--gpu", default="L4")
    p_run.add_argument("--keep", action="store_true")

    p_pull = sub.add_parser("pull", help="Download remote artifact from Colab to local workspace")
    p_pull.add_argument("-s", "--session", required=True)
    p_pull.add_argument("--remote", required=True)
    p_pull.add_argument("--local", required=True)

    p_stop = sub.add_parser("stop", help="Stop a Colab session to conserve compute units")
    p_stop.add_argument("-s", "--session", required=True)

    p_adopt = sub.add_parser("adopt", help="Adopt an active Colab Web/IDE session into local CLI control")
    p_adopt.add_argument("-s", "--session", default="adopted-gpu", help="Local alias to bind")
    p_adopt.add_argument("--endpoint", default=None, help="Optional specific endpoint ID")

    sub.add_parser("stop-all", help="Unassign ALL active Colab sessions (including orphan [?] web sessions)")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    client = ColabHybridClient()

    if args.cmd == "status":
        print("=== Compute Units & Active Assignments ===")
        print(client.usage())
        print("\n=== Active Colab Sessions ===")
        print(client.sessions())
    elif args.cmd == "provision":
        tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
        tier = client.provision_with_fallback(args.session, gpu_tiers=tiers, high_mem=not args.no_high_mem)
        print(json.dumps({"session": args.session, "allocated_tier": tier, "url": client.url(args.session)}, indent=2))
    elif args.cmd == "url":
        print(client.url(args.session, open_browser=args.open))
    elif args.cmd == "ls":
        print("\n".join(client.ls(args.session, args.path)))
    elif args.cmd == "sync":
        info = client.sync_directory(args.session, args.src, args.remote_dir)
        print(json.dumps(info, indent=2))
    elif args.cmd == "stage-bundle":
        info = client.stage_experiment_bundle(args.session, args.src, args.remote_dir, args.entry)
        print(json.dumps(info, indent=2))
    elif args.cmd == "exec":
        if args.file:
            print(client.exec_file(args.session, args.file))
        elif args.code:
            print(client.exec_code(args.session, args.code))
        else:
            print(client.exec_code(args.session, sys.stdin.read()))
    elif args.cmd == "run-ephemeral":
        print(client.run_ephemeral(args.file, gpu=args.gpu, keep=args.keep))
    elif args.cmd == "pull":
        client.download_file(args.session, args.remote, args.local)
        print(f"Downloaded {args.remote} -> {args.local}")
    elif args.cmd == "stop":
        print(client.stop(args.session))
    elif args.cmd == "adopt":
        print(json.dumps(client.adopt_session(args.session, endpoint=args.endpoint), indent=2))
    elif args.cmd == "stop-all":
        print(json.dumps(client.stop_all_sessions(), indent=2))


if __name__ == "__main__":
    main()
