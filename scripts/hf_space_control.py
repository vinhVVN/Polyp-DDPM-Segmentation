"""Owner CLI for controlling the Hugging Face ZeroGPU Space lifecycle (status/start/stop/quota).

Requires `HF_TOKEN` (Write permission on the Space) via environment variable or `--token`.
Never expose this script as an unauthenticated public Streamlit action.
"""

import argparse
import os
import sys
from huggingface_hub import HfApi


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manage PolypGen Hugging Face ZeroGPU Space lifecycle.",
        epilog=(
            "Windows PowerShell examples:\n"
            "  $env:HF_TOKEN='hf_xxx'; python scripts/hf_space_control.py status --space username/polypgen-zerogpu\n"
            "  python scripts/hf_space_control.py stop --space username/polypgen-zerogpu\n"
            "  python scripts/hf_space_control.py start --space username/polypgen-zerogpu\n"
            "  python scripts/hf_space_control.py quota --space username/polypgen-zerogpu\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("action", choices=["status", "start", "stop", "quota"], help="Lifecycle action")
    parser.add_argument("--space", default=os.getenv("HF_SPACE_ID", ""), help="Space ID (username/space-name)")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN", ""), help="HF token with write access")
    args = parser.parse_args()

    if not args.space:
        print("Error: --space or HF_SPACE_ID environment variable is required.", file=sys.stderr)
        return 2

    token = args.token.strip() or None
    if args.action in ("start", "stop") and not token:
        print(f"Error: HF_TOKEN is required for '{args.action}'.", file=sys.stderr)
        return 2

    api = HfApi(token=token)

    if args.action == "status":
        rt = api.get_space_runtime(repo_id=args.space)
        print(f"Space: {args.space}")
        print(f"  Stage:              {rt.stage}")
        print(f"  Active Hardware:    {rt.hardware}")
        print(f"  Requested Hardware: {rt.requested_hardware}")
        return 0

    if args.action == "start":
        rt = api.restart_space(repo_id=args.space)
        print(f"Space '{args.space}' restart requested. Current stage: {rt.stage}")
        return 0

    if args.action == "stop":
        rt = api.pause_space(repo_id=args.space)
        print(f"Space '{args.space}' paused. Current stage: {rt.stage}")
        return 0

    if args.action == "quota":
        rt = api.get_space_runtime(repo_id=args.space)
        print(f"Space: {args.space} | Stage: {rt.stage} | Hardware: {rt.hardware}")
        if token:
            who = api.whoami()
            print(f"Authenticated User: {who.get('name')} (plan/pro: {who.get('isPro', False)})")
        print(
            "Note: ZeroGPU allocates GPU only during @spaces.GPU calls and counts free-tier quota "
            "by reserved function duration (not hourly dedicated GPU billing). "
            "Check exact remaining daily ZeroGPU seconds at https://huggingface.co/settings/billing or Space Logs."
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
