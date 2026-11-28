"""Re-run the v0.1 audit against a checkout of the `v0.1-hackathon` tag.

Example (from a worktree of the tag):

    uv run --extra cu130 python scripts/audit_v01.py \
        --outputs ../v01/outputs --oyez ../v01/oyez-data --readme ../v01/README.md

Equivalent to `sigma-val audit-v01 ...`; writes results/v01_audit/v01_diagnostics.json.
"""

import sys

from sigma_val.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["audit-v01", *sys.argv[1:]]))
