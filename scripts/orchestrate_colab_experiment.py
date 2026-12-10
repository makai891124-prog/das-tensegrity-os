"""Local Driver Orchestrating End-to-End Cloud GPU Verification via `ColabHybridClient`.

Supports two execution modes:
  1. Default (`--direct`): Full pure-CLI execution (`provision` -> `stage` -> `exec` -> `pull` -> `stop`)
     for unrestricted local developer terminals (`wss://` WebSocket enabled).
  2. Proxy-Safe Hybrid (`--stage-only` followed by `--pull-and-stop`):
     Uploads the self-contained codebase + real WikiText-103 `.u16` slices + `/content/run_staged_bundle.py`
     over pure HTTPS REST (`colab upload`), prints the `colab url -s <session>` browser attachment URL
     for running `!python3 -u /content/run_staged_bundle.py` on the exact CLI-provisioned GPU VM, and
     then pulls `/content/colab_cloud_scale_report.json` over HTTPS REST and stops the VM!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from colab_hybrid_client import ColabHybridClient

DATA_DIR = ROOT.parent / "data_wikitext103_full"
RES_DIR = ROOT / "results"


def build_wt103_extra_blobs(max_train_tokens: int = 4_194_304) -> list[tuple[str, bytes]]:
    tr_raw = (DATA_DIR / "wt103_bpe8k_train.u16").read_bytes()[: max_train_tokens * 2]
    va_raw = (DATA_DIR / "wt103_bpe8k_valid.u16").read_bytes()
    te_raw = (DATA_DIR / "wt103_bpe8k_test.u16").read_bytes()
    return [
        ("wt103_data/wt103_train_slice.u16", tr_raw),
        ("wt103_data/wt103_valid.u16", va_raw),
        ("wt103_data/wt103_test.u16", te_raw),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="das-pro-gpu")
    ap.add_argument("--tiers", default="L4,G4,T4", help="Comma-separated GPU fallback order (e.g. A100,L4,G4,T4)")
    ap.add_argument("--adopt", action="store_true", help="Adopt an already-active Colab Web/IDE GPU session")
    ap.add_argument("--stage-only", action="store_true", help="Upload bundle over HTTPS REST and print attach URL")
    ap.add_argument("--pull-and-stop", action="store_true", help="Pull cloud report JSON over HTTPS REST and stop VM")
    ap.add_argument("--keep-alive", action="store_true", help="Do not stop session after `--pull-and-stop`")
    args = ap.parse_args()

    client = ColabHybridClient()
    session = args.session

    print("[Local->Colab] Checking Colab compute units & active sessions...")
    print(client.usage())
    active = client.sessions()
    print("Active sessions:\n", active)

    if args.pull_and_stop:
        local_report = RES_DIR / "colab_cloud_scale_report.json"
        print(f"\n[Local->Colab] Pulling `/content/colab_cloud_scale_report.json` from `{session}`...")
        client.download_file(session, "/content/colab_cloud_scale_report.json", local_report)
        print("   -> Downloaded cloud report:", local_report)
        if not args.keep_alive:
            print(f"\n[Safety Guardrail] Stopping CLI session `{session}` so zero compute units leak...")
            print(client.stop(session))
            print("Remaining balance:\n", client.usage())
        return

    if args.adopt:
        print(f"[Local->Colab] Adopting active Colab GPU assignment as `{session}`...")
        adopted = client.adopt_session(session, prefer_gpu=True)
        print("   ->", json.dumps(adopted))
    elif session not in active:
        tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
        print(f"[Local->Colab] Provisioning `{session}` with automatic GPU tier cascade {tiers}...")
        tier = client.provision_with_fallback(session, gpu_tiers=tiers, high_mem=True)
        print(f"   -> Allocated Cloud GPU Tier: {tier}")

    print("\n[Local->Colab] Packing & uploading local `das-tensegrity-os` + 4.19M real WikiText-103 tokens over HTTPS REST...")
    blobs = build_wt103_extra_blobs(max_train_tokens=4_194_304)
    staged = client.stage_experiment_bundle(
        session=session,
        local_dir=ROOT,
        remote_dir="/content/das-tensegrity-os",
        entry_script_rel="scripts/remote_colab_scale_payload.py",
        extra_blobs=blobs,
    )
    print(json.dumps(staged, indent=2))

    if args.stage_only:
        print("\n[Hybrid Mode Ready] Attach Colab UI to this exact CLI VM via URL above and run:")
        print("   !python3 -u /content/run_staged_bundle.py")
        return

    print("\n[Local->Colab] Executing `/content/run_staged_bundle.py` on Cloud GPU (`--timeout 0`)...")
    try:
        out = client.exec_code(session, "import runpy; runpy.run_path('/content/run_staged_bundle.py', run_name='__main__')", idle_timeout_sec=0.0)
        print(out)
        local_report = RES_DIR / "colab_cloud_scale_report.json"
        client.download_file(session, "/content/colab_cloud_scale_report.json", local_report)
        client.export_session_notebook(session, RES_DIR / "colab_cli_execution_trace.ipynb")
        print("   -> Saved cloud report:", local_report)
    finally:
        print(f"\n[Safety Guardrail] Stopping CLI session `{session}` so zero compute units leak...")
        print(client.stop(session))
        print("Remaining balance:\n", client.usage())


if __name__ == "__main__":
    main()
