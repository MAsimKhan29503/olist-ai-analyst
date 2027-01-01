import argparse
import json
import sys

from stages import check_stage, promote_stage, train_stage

parser = argparse.ArgumentParser()
parser.add_argument("stage", choices=["check", "train", "promote"])
parser.add_argument("--as-of", required=True)
parser.add_argument("--force", action="store_true")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

if args.stage == "check":
    result = check_stage(args.as_of, args.force)
    print(json.dumps({k: v for k, v in result.items() if k != "drift"}, indent=1))
    if result["status"] == "stopped":
        print("The data checks failed, so the pipeline stops here.")
        sys.exit(1)
elif args.stage == "train":
    result = train_stage(args.as_of, args.dry_run)
    keys = ("champion_version", "challenger_version", "champion_metrics", "challenger_metrics", "decision")
    print(json.dumps({k: result[k] for k in keys}, indent=1))
else:
    print(promote_stage(args.as_of)["message"])