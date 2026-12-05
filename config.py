"""
Project settings.

Every step reads its parameters from this file, so all assumptions sit in
one place and can be quoted in the methodology chapter of the report.
"""
import os

# --------------------------------------------------------------- project
PROJECT_TITLE = ("From Transactions to Strategy: An Analytical Study of "
                 "Customer Intelligence for Cross-Selling in Online Retail")
AUTHOR = "Your Name"                      # shown in the dashboard footer
INSTITUTE = "Dr. D. Y. Patil Vidyapeeth, Centre for Online Learning, Pune"
GITHUB_URL = "https://github.com/<username>/retail-customer-intelligence"
DATA_URL = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"

# ----------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")
DOCS_DIR = os.path.join(BASE_DIR, "docs")           # GitHub Pages folder

RAW_XLSX = os.path.join(DATA_DIR, "online_retail_II.xlsx")
CLEAN_CSV = os.path.join(DATA_DIR, "clean_transactions.csv")

# -------------------------------------------------------------- cleaning
# Stock codes that are fees, postage, samples or adjustments, not products.
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "D", "C2", "CRUK", "PADS", "BANK CHARGES",
    "AMAZONFEE", "ADJUST", "ADJUST2", "TEST001", "TEST002", "S", "B",
    "SP1002", "GIFT",
}

# ---------------------------------------------------------- segmentation
K_MIN, K_MAX = 2, 8          # range of k tried for the elbow method
K_FINAL = 4                  # number of segments used (confirm with the elbow chart)
KMEANS_RESTARTS = 10         # independent runs; the lowest-error run is kept
KMEANS_MAX_ITER = 100
SILHOUETTE_SAMPLE = 2000     # customers sampled to compute the silhouette score
RANDOM_SEED = 42

# --------------------------------------------------------- market basket
MIN_SUPPORT = 0.01           # item set must appear in at least 1% of invoices
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.5
MAX_ITEMSET_SIZE = 3

# ------------------------------------------------------------------- CLV
PREDICTION_MONTHS = 6        # predict each customer's spend in the next 6 months
PROFIT_MARGIN = 0.10         # assumed margin (the dataset has no cost data)
CUSTOMER_LIFESPAN_YEARS = 3  # assumed expected customer lifespan
TEST_SHARE = 0.30            # share of customers held out to test the model
MIN_OBSERVATION_DAYS = 90    # floor used when annualising purchase frequency

# ------------------------------------------------------------ hypotheses
ALPHA = 0.05
PARETO_THRESHOLD = 0.70      # H3: top 20% of customers give >= 70% of revenue
BOOTSTRAP_RUNS = 1000

# ------------------------------------------------------------ cross-sell
RECOMMENDATIONS_PER_CUSTOMER = 3
