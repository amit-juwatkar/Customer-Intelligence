"""Run the complete analysis: python run_all.py

Optional: python run_all.py 3   -> start from step 3 (earlier outputs are reused).
"""
import sys
import time

from retail import (step1_prepare, step2_sales, step3_segmentation, step4_basket, step5_clv,
                    step6_hypotheses, step7_recommender, step8_dashboard)
from retail.utils import ensure_dirs

STEPS = [
    ("Prepare and clean the data", step1_prepare),
    ("Sales patterns", step2_sales),
    ("Customer segmentation (RFM + K-means)", step3_segmentation),
    ("Market basket analysis (Apriori)", step4_basket),
    ("Customer lifetime value (ML models)", step5_clv),
    ("Hypothesis tests", step6_hypotheses),
    ("AI cross-sell and upsell engine", step7_recommender),
    ("Dashboard", step8_dashboard),
]


def main():
    start_at = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    ensure_dirs()
    t0 = time.time()
    for i, (label, module) in enumerate(STEPS, 1):
        if i < start_at:
            continue
        t = time.time()
        print(f"\n[{i}/{len(STEPS)}] {label}")
        module.run()
        print(f"   done in {time.time() - t:.0f}s")
    print(f"\nAll steps finished in {(time.time() - t0) / 60:.1f} minutes. Open docs/index.html to view the dashboard.")


if __name__ == "__main__":
    main()
