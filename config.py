"""
Project settings.

Every step reads its parameters from this file, so all assumptions sit in
one place and can be quoted in the methodology chapter of the report.
"""
import os

# --------------------------------------------------------------- project
PROJECT_TITLE = "From Transactions to Strategy: Customer Intelligence for Online Retail"
AUTHOR = "Juwatkar Amit Tukaram"          # shown in the dashboard footer
INSTITUTE = "Dr. D. Y. Patil Vidyapeeth, Centre for Online Learning, Pune"
GITHUB_URL = "https://github.com/amit-juwatkar/Customer-Intelligence"
DASHBOARD_URL = "https://amit-juwatkar.github.io/Customer-Intelligence/"
DATA_URL = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"

# ----------------------------------------------------------------- paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")
DOCS_DIR = os.path.join(BASE_DIR, "docs")            # GitHub Pages folder
RAW_XLSX = os.path.join(DATA_DIR, "online_retail_II.xlsx")
CLEAN_CSV = os.path.join(DATA_DIR, "clean_transactions.csv.gz")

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
KMEANS_RESTARTS = 10         # independent runs (n_init); the lowest-error run is kept
SILHOUETTE_SAMPLE = 5000     # customers sampled to compute the silhouette score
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
TEST_SHARE = 0.30            # share of customers held out to test the models
MIN_OBSERVATION_DAYS = 90    # floor used when annualising purchase frequency
HIGH_TIER_SHARE = 0.20       # top 20% by predicted spend = High tier
MEDIUM_TIER_SHARE = 0.30     # next 30% = Medium tier

# Machine-learning models compared for spend prediction (scikit-learn)
RF_PARAMS = {"n_estimators": 300, "min_samples_leaf": 5, "n_jobs": -1}
GB_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3,
             "subsample": 0.8, "loss": "huber"}

# ------------------------------------------------------------ hypotheses
ALPHA = 0.05
PARETO_THRESHOLD = 0.70      # H3: top 20% of customers give >= 70% of revenue
BOOTSTRAP_RUNS = 1000

# ------------------------------------------------- AI cross-sell / upsell
RECOMMENDATIONS_PER_CUSTOMER = 3
CF_NEIGHBOURS = 30           # similar items kept per product (item-based CF)
HYBRID_WEIGHT_CF = 0.6       # default weight of collaborative filtering (rules get 1 - this)
HYBRID_WEIGHT_GRID = [1.0, 0.8, 0.6, 0.4, 0.2]   # CF weights tried on the validation window
UPSELL_PRICE_FACTOR = 1.5    # upsell item must cost >= 1.5x what the customer usually pays
UPSELL_TIERS = {"High", "Medium"}   # value tiers that receive an upsell offer

# Keywords used to group products into categories (for upsell within a group).
# The first keyword found in the description decides the group.
PRODUCT_GROUPS = [
    "BAG", "MUG", "CUP", "CANDLE", "T-LIGHT", "LANTERN", "LIGHT", "CUSHION",
    "CARD", "BOX", "TIN", "SIGN", "FRAME", "CLOCK", "BOTTLE", "DOORMAT",
    "CAKE", "BAKING", "TEA", "JAR", "BOWL", "PLATE", "NAPKIN", "PAPER",
    "WRAP", "RIBBON", "BUNTING", "DECORATION", "ORNAMENT", "HEART", "STAR",
    "BIRD", "GARDEN", "HOOK", "HANGER", "PURSE", "UMBRELLA", "NOTEBOOK",
    "PEN", "PENCIL", "STICKER", "TOY", "DOLL", "JEWELLERY", "NECKLACE",
    "BRACELET", "EARRINGS", "SOAP", "TOWEL", "APRON", "OVEN GLOVE",
]
