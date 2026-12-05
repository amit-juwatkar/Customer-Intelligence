"""
Run the whole analysis in order.

    python run_all.py            run every step (step 1 is skipped if clean data exists)
    python run_all.py --refresh  re-read the Excel file and rerun everything
    python run_all.py --from 4   start from step 4 (earlier outputs must exist)
"""
import os
import sys
import time

import config
from retail import (step1_prepare, step2_eda, step3_segmentation, step4_market_basket,
                    step5_clv, step6_hypotheses, step7_cross_sell, step8_dashboard, utils)

STEPS = [
    (1, "Data preparation", step1_prepare),
    (2, "Exploratory analysis", step2_eda),
    (3, "Customer segmentation", step3_segmentation),
    (4, "Market basket analysis", step4_market_basket),
    (5, "Customer lifetime value", step5_clv),
    (6, "Hypothesis testing", step6_hypotheses),
    (7, "Cross-sell strategy", step7_cross_sell),
    (8, "Dashboard", step8_dashboard),
]


def main(args):
    start_from = int(args[args.index("--from") + 1]) if "--from" in args else 1
    refresh = "--refresh" in args
    t0 = time.time()
    for number, label, module in STEPS:
        if number < start_from:
            continue
        if number == 1 and not refresh and os.path.exists(config.CLEAN_CSV):
            print("\n=== Step 1: data preparation ===\n   clean data already exists; "
                  "skipping (use --refresh to rebuild)")
            continue
        with utils.Timer(f"Step {number}: {label.lower()}"):
            module.run()
    print(f"\nAll steps finished in {time.time() - t0:.0f} s.")
    print(f"Results: {config.OUTPUT_DIR}")
    print(f"Dashboard: {os.path.join(config.DOCS_DIR, 'index.html')}")


if __name__ == "__main__":
    main(sys.argv[1:])
