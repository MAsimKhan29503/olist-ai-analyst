import argparse

import pandas as pd

from stages import check_stage, promote_stage, train_stage


def run_cycle(as_of, force=False, dry_run=False):
    check = check_stage(as_of, force)
    w = check["windows"]
    print(f"as_of {as_of}")
    print(f"  train   {w['train_start']} to {w['train_end']}  ({check['train_rows']} rows)")
    print(f"  holdout {w['holdout_start']} to {w['holdout_end']}  ({check['holdout_rows']} rows)")
    print(f"  champion: version {check['champion_version']}, trained before {check['champion_train_end']}")
    if check["status"] == "stopped":
        print("STOPPED. The checks failed:")
        for problem in check["problems"]:
            print("  -", problem)
        return check
    print(f"  drift vs the champion's training data: alerts {check['alerts'] or 'none'}, "
          f"late-rate shift {check['late_rate_shift']:+.1%}")
    if not check["retrain"]:
        print("SKIPPED. No feature drift alert, so no retraining (use --force to train anyway).")
        return check

    train = train_stage(as_of, dry_run)
    table = pd.DataFrame({"champion": train["champion_metrics"], "challenger": train["challenger_metrics"]})
    print("\n" + table.round(3).to_string())
    decision = train["decision"]
    print("\nGATE:", "PROMOTE" if decision["promote"] else "REJECT", "-", "; ".join(decision["reasons"]))
    print(promote_stage(as_of)["message"])
    return train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", required=True, help="pretend today is this date, e.g. 2018-07-01")
    parser.add_argument("--force", action="store_true", help="train even without a drift alert")
    parser.add_argument("--dry-run", action="store_true", help="log the run but change nothing in the registry")
    args = parser.parse_args()
    run_cycle(args.as_of, force=args.force, dry_run=args.dry_run)