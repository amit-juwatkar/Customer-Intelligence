# From Transactions to Strategy: Customer Intelligence for Cross-Selling in Online Retail

An analytical study of customer intelligence for cross-selling, using two years of real transactions from a UK online retailer. The project segments customers, finds products bought together, predicts customer value, and turns these insights into a cross-selling strategy for each segment.

**Everything is written in pure Python (standard library only).** There are no pip installs, paid tools or third-party APIs. Every algorithm (K-means, Apriori, regression, statistical tests, charts, Excel reader) is coded from scratch, so each line can be explained.

- **Live dashboard:** `https://<username>.github.io/retail-customer-intelligence/`
- **Data:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0)

---

## What the project does

| Step | Module | Objectives | Output |
|---|---|---|---|
| 1 | `step1_prepare.py` | Clean the data | `data/clean_transactions.csv`, `01_cleaning_log.csv` |
| 2 | `step2_eda.py` | Sales by month, product and country | `02_*.csv`, `kpis.json`, 4 charts |
| 3 | `step3_segmentation.py` | RFM + K-means segmentation | `03_customer_segments.csv`, `03_segment_profile.csv`, elbow and silhouette charts |
| 4 | `step4_market_basket.py` | Apriori association rules | `04_association_rules.csv`, `04_frequent_bundles.csv` |
| 5 | `step5_clv.py` | Historical CLV and 6-month spend prediction | `05_customer_value.csv`, `05_model_metrics.csv` |
| 6 | `step6_hypotheses.py` | Tests of hypotheses H1 to H4 | `06_hypothesis_tests.csv` |
| 7 | `step7_cross_sell.py` | Segment strategy and top-3 offers per customer | `07_segment_strategy.csv`, `07_customer_recommendations.csv` |
| 8 | `step8_dashboard.py` | Results web page | `docs/index.html` |

All tables go to `outputs/` (they open in Excel) and all charts go to `outputs/charts/` as SVG files (they can be inserted into Word or PowerPoint).

## How to run

1. Install **Python 3.10 or later** from [python.org](https://www.python.org/downloads/). Nothing else is needed.
2. Download the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/502/online+retail+ii), unzip it, and put `online_retail_II.xlsx` in the `data/` folder. Do not edit or re-save the file.
3. Open a terminal in the project folder and run:

```
python run_all.py
```

On Mac or Linux, use `python3` instead of `python`. The first run takes about 2–3 minutes, mostly to read the 1-million-row Excel file. Later runs reuse the cleaned data.

| Command | What it does |
|---|---|
| `python run_all.py` | Runs all 8 steps |
| `python run_all.py --refresh` | Re-reads the Excel file and reruns everything |
| `python run_all.py --from 4` | Starts from step 4 (earlier outputs must exist) |
| `python -m retail.step3_segmentation` | Runs one step on its own |

4. Open `docs/index.html` in a browser to see the dashboard.

## Settings and assumptions

All parameters are in `config.py`, including number of segments, support and confidence thresholds, profit margin, prediction window and significance level. Change them there, not in the code.

- **Segments (`K_FINAL = 4`):** after the first run, check `outputs/charts/03_elbow.svg` and `03_elbow_silhouette.csv`. If the elbow or silhouette points to a different k, update `K_FINAL` and run `python run_all.py --from 3`.
- **Profit margin (10%) and lifespan (3 years):** assumed, because the dataset has no cost data.
- **Market basket:** minimum support 1%, minimum confidence 30%, minimum lift 1.5.

## Methods in brief

- **Cleaning:** removes cancelled invoices, missing customer IDs, zero or negative quantities and prices, non-product codes (postage, fees) and duplicates.
- **RFM:** recency (days since last purchase), frequency (number of invoices) and monetary value (total spend). Values are log-transformed and standardised before clustering.
- **K-means:** k-means++ starting points, 10 restarts. The number of segments is chosen with the elbow method and the silhouette score.
- **Apriori:** support, confidence and lift for item sets of up to 3 products.
- **CLV:** historical CLV = average order value × purchases per year × lifespan × margin. Future spend is predicted with a linear regression trained on the first 18 months and tested on 30% of customers it has not seen, compared against a "last 6 months" baseline.
- **Hypotheses:** one-way ANOVA (H1), Pearson correlation (H2), Pareto share with a bootstrap confidence interval (H3), and chi-square tests with Bonferroni correction (H4).
- **Cross-selling:** a customer who has bought the "if" side of a rule but not the "then" product is offered that product. Offers are ranked by confidence × lift and prioritised by predicted value.

## Publishing the dashboard (working URL)

1. Run the project so that `docs/index.html` exists.
2. In `config.py`, set `AUTHOR` and `GITHUB_URL`, then run `python run_all.py --from 8`.
3. Push the project to GitHub (see below).
4. On GitHub, go to **Settings → Pages**, choose branch `main` and folder `/docs`, then click **Save**.
5. After 1–2 minutes the dashboard is live at `https://<username>.github.io/retail-customer-intelligence/`.

```
git init
git add .
git commit -m "Retail customer intelligence project"
git branch -M main
git remote add origin https://github.com/<username>/retail-customer-intelligence.git
git push -u origin main
```

The data files are excluded by `.gitignore`, because the dataset is downloaded from UCI.

## Project structure

```
retail-customer-intelligence/
├── config.py              settings and assumptions
├── run_all.py             runs all steps in order
├── retail/
│   ├── xlsx_reader.py     reads Excel files with the standard library
│   ├── stats.py           descriptive statistics, ANOVA, correlation, chi-square, bootstrap
│   ├── kmeans.py          K-means and silhouette score
│   ├── apriori.py         Apriori and association rules
│   ├── regression.py      linear regression and accuracy measures
│   ├── charts.py          SVG charts
│   ├── utils.py           file helpers
│   └── step1_ … step8_    the eight analysis steps
├── data/                  put online_retail_II.xlsx here
├── outputs/               result tables (CSV) and charts (SVG)
└── docs/                  dashboard (GitHub Pages)
```

## Limitations

The data comes from a single UK retailer, and many of its customers are wholesalers. It covers 2009–2011 and has no cost or demographic data, so findings should be generalised with care.

## Author

Your Name · MBA (Artificial Intelligence & Machine Learning) · Dr. D. Y. Patil Vidyapeeth, Centre for Online Learning, Pune

Data: Chen, D. (2019). Online Retail II. UCI Machine Learning Repository.
