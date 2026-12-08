# From Transactions to Strategy: Customer Intelligence for Online Retail

MBA project (Artificial Intelligence & Machine Learning), Dr. D. Y. Patil Vidyapeeth, Centre for Online Learning, Pune.

The project uses the UCI **Online Retail II** dataset (1,067,371 transactions of a UK online gift-ware retailer, Dec 2009 – Dec 2011). It turns those transactions into AI-based, segment-wise cross-selling and upselling strategies.

- **Live dashboard:** https://amit-juwatkar.github.io/Customer-Intelligence/
- **Dataset:** https://archive.ics.uci.edu/dataset/502/online+retail+ii

## What the framework does

| Step | Objectives | Technique | Main outputs |
|---|---|---|---|
| 1 Prepare | 1 | Six cleaning rules, each logged | `01_cleaning_log.csv`, clean data |
| 2 Sales | 2–3 | Descriptive statistics, trends | `kpis.json`, monthly / product / country tables |
| 3 Segments | 4–6 | RFM, log + standardise, K-means (k-means++), elbow and silhouette (scikit-learn) | `03_customer_segments.csv`, `03_segment_profile.csv` |
| 4 Basket | 7–8 | Apriori, support / confidence / lift (mlxtend) | `04_association_rules.csv`, `04_frequent_bundles.csv` |
| 5 Customer value | 9–10 | Historical CLV; ML spend prediction with linear regression, random forest and gradient boosting, compared with a baseline on held-out customers | `05_model_metrics.csv`, `05_customer_value.csv` |
| 6 Hypotheses | H1–H4 | ANOVA, Pearson, bootstrap, chi-square with Bonferroni correction (SciPy) | `06_hypothesis_tests.csv` |
| 7 AI cross-sell and upsell | 11 | Item-based collaborative filtering blended with association rules, plus upsell within product groups; tested by hit rate@3 | `07_customer_recommendations.csv`, `07_recommender_eval.csv`, `07_segment_strategy.csv` |
| 8 Dashboard | 12 | Interactive Plotly page with segment and country filters | `docs/index.html` |

### Time-based validation
- **Cut-off date:** 10 June 2011, which is six months before the day after the last transaction (9 December 2011). The last six months of data form the test period.
- **Spend prediction:** behaviour before the cut-off predicts each customer's spend in the following six months. Models are trained on 70% of customers and tested on the other 30%.
- **Recommendations:** the hybrid weight is chosen on the six months *before* the cut-off. The engine is then tested on the six months *after* it, which were never used for tuning.
- **Hit rate@3:** the share of customers who bought at least one of their three recommended new products.

## How to run

1. Install Python 3.10 or later.
2. Install the libraries:
   ```
   python -m pip install -r requirements.txt
   ```
3. Download `online_retail_II.xlsx` from the dataset link above and place it in the `data` folder.
4. Run everything:
   ```
   python run_all.py
   ```
   On Mac or Linux, use `python3 run_all.py`. The first run spends a few minutes reading the Excel file.
   - To re-run from a later step: `python run_all.py 5`
5. Open `docs/index.html` in a browser. Tables are written to `outputs/`, and charts (PNG and SVG) to `outputs/charts/`.

All settings and assumptions are in `config.py`: thresholds, number of segments, profit margin, model parameters and hybrid weights.

## Publishing the dashboard
Push the repository to GitHub. Then go to **Settings → Pages**, choose **Deploy from a branch**, and select `main` with the `/docs` folder. The site is served at the dashboard URL above.

## Project structure
```
Customer-Intelligence/
├── config.py              settings and assumptions
├── run_all.py             runs all eight steps in order
├── requirements.txt       Python libraries
├── retail/
│   ├── utils.py           file and chart helpers
│   ├── step1_prepare.py   ... step8_dashboard.py
│   └── dashboard_template.html
├── data/                  online_retail_II.xlsx goes here (not committed)
├── outputs/               result tables (CSV/JSON) and charts (PNG/SVG)
└── docs/                  dashboard published with GitHub Pages
```

## Libraries
pandas, NumPy, scikit-learn, SciPy, mlxtend, openpyxl, matplotlib, and Plotly.js (loaded in the browser). All are free and open source.

If mlxtend is not installed, step 4 uses a built-in implementation of the same Apriori algorithm.

## Version 2 changes (aligned with the revised proposal)
- **Libraries:** moved from the standard library only to pandas, scikit-learn, SciPy, mlxtend and Plotly.
- **Spend prediction:** linear regression, random forest and gradient boosting are now compared, and the best model on held-out customers is selected.
- **Recommendations:** the rule-based offer engine is replaced by an AI cross-sell and upsell engine. It blends item-based collaborative filtering with association rules, adds an upsell offer, and is evaluated by hit rate@3.
- **Dashboard:** now an interactive Plotly dashboard with five views (sales, segments, associations, customer value, recommendations), segment and country filters, and a customer lookup.
- **Removed files:** the version 1 modules `xlsx_reader.py`, `kmeans.py`, `apriori.py`, `regression.py`, `stats.py` and `charts.py` are no longer needed.
