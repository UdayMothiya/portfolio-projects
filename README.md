# E-commerce profit analysis

Read CASE-STUDY.md for the findings, accounting assumptions and Upwork description.

Run the workflow from the project directory with Python 3.11 or newer:

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The script regenerates the synthetic source data, removes duplicate rows, standardizes
channel labels, calculates order-level contribution profit, summarizes performance,
and evaluates a checkout loss-risk model. The dashboard PNG is generated one level
above this directory. The archive also contains a copy in the project folder.

- orders_raw.csv contains the simulated order export.
- orders_clean.csv contains one row per order, ready to import into Excel or Power BI.
- product_summary.csv, monthly_summary.csv and channel_summary.csv contain aggregates.
- holdout_scores.csv contains model scores and observed outcomes for the test period.

For a Power BI report, import orders_clean.csv and use these measures:

```dax
Net Sales = SUM(orders_clean[net_sales])
Contribution Profit = SUM(orders_clean[profit])
Contribution Margin = DIVIDE([Contribution Profit], [Net Sales])
Loss Order Rate = DIVIDE(CALCULATE(COUNTROWS(orders_clean), orders_clean[loss_order] = TRUE()), COUNTROWS(orders_clean))
```

Set order_date to Date and loss_order to True/False. Use the measures on KPI cards,
order_date on a monthly trend chart, and product on a contribution-profit bar chart.
