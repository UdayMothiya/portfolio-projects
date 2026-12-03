from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
catalog = pd.DataFrame([
    ("USB hub", "Electronics", 34, 19, 4, .10),
    ("Headphones", "Electronics", 74, 45, 5, .13),
    ("Monitor stand", "Electronics", 57, 37, 9, .10),
    ("Desk lamp", "Home", 48, 25, 6, .08),
    ("Storage bins", "Home", 39, 22, 8, .08),
    ("Throw blanket", "Home", 49, 20, 6, .09),
    ("Yoga mat", "Fitness", 34, 14, 6, .07),
    ("Adjustable dumbbell", "Fitness", 99, 73, 16, .15),
    ("Resistance bands", "Fitness", 24, 8, 4, .06),
], columns=["product", "category", "unit_price", "unit_cost", "base_shipping", "base_return"])
n = 10000
lines = catalog.iloc[rng.choice(len(catalog), n, p=[.12,.14,.09,.10,.09,.12,.10,.15,.09])].reset_index(drop=True)
lines.insert(0, "order_id", np.arange(1, n + 1))
lines["order_date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
lines["channel"] = rng.choice(["Direct", "Marketplace"], n, p=[.62, .38])
lines["zone"] = rng.choice(["Near", "Far"], n, p=[.72, .28])
lines["units"] = rng.choice([1, 2, 3], n, p=[.83, .14, .03])
holiday = lines.order_date.dt.month.ge(11).to_numpy()
lines["discount_rate"] = rng.choice([0, .1, .2, .3], n, p=[.44, .29, .20, .07])
lines.loc[holiday, "discount_rate"] = rng.choice([.1, .2, .3], holiday.sum(), p=[.34, .41, .25])
lines["shipping_estimate"] = lines.base_shipping * np.where(lines.zone.eq("Far"), 1.65, 1) * (1 + .35 * (lines.units - 1))
lines["shipping_actual"] = (lines.shipping_estimate * rng.lognormal(-.01, .18, n)).round(2)
return_probability = lines.base_return + .035 * holiday + .025 * lines.channel.eq("Marketplace")
lines["returned"] = rng.random(n) < return_probability
lines["restocked"] = lines.returned & (rng.random(n) < .86)
raw = lines.drop(columns=["base_return", "base_shipping"]).sort_values("order_date")
raw = pd.concat([raw, raw.sample(40, random_state=42)], ignore_index=True)
raw["channel"] = raw.channel.map({"Direct": " direct ", "Marketplace": "MARKETPLACE"})
raw.to_csv(ROOT / "orders_raw.csv", index=False)

orders = pd.read_csv(ROOT / "orders_raw.csv", parse_dates=["order_date"]).drop_duplicates()
assert orders.order_id.is_unique and len(orders) == n
orders["channel"] = orders.channel.str.strip().str.title()
orders["gross_sales"] = orders.unit_price * orders.units
orders["discount"] = (orders.gross_sales * orders.discount_rate).round(2)
orders["charged_sales"] = orders.gross_sales - orders.discount
orders["refund"] = orders.charged_sales.where(orders.returned, 0)
orders["net_sales"] = orders.charged_sales - orders.refund
orders["retained_cogs"] = (orders.units * orders.unit_cost).where(~orders.restocked, 0)
orders["fees"] = (orders.charged_sales * np.where(orders.channel.eq("Marketplace"), .12, .03)).round(2)
orders["return_shipping"] = (orders.shipping_estimate * .65).where(orders.returned, 0).round(2)
orders["profit"] = (orders.net_sales - orders.retained_cogs - orders.shipping_actual - orders.fees - orders.return_shipping).round(2)
orders["loss_order"] = orders.profit.lt(0)
orders.to_csv(ROOT / "orders_clean.csv", index=False)

products = orders.groupby("product").agg(orders=("order_id","size"), net_sales=("net_sales","sum"),
    profit=("profit","sum"), return_rate=("returned","mean"), loss_rate=("loss_order","mean"))
products["margin"] = products.profit / products.net_sales
products = products.sort_values("profit")
products.to_csv(ROOT / "product_summary.csv")
monthly = orders.groupby(orders.order_date.dt.to_period("M")).agg(net_sales=("net_sales","sum"), profit=("profit","sum"))
monthly.to_csv(ROOT / "monthly_summary.csv")
channels = orders.groupby("channel").agg(net_sales=("net_sales","sum"), profit=("profit","sum"))
channels["margin"] = channels.profit / channels.net_sales
channels.to_csv(ROOT / "channel_summary.csv")

# Only fields available at checkout. October provides a simulated 30-day
# return-label maturity gap between training and the November test period.
categorical = ["product", "channel", "zone"]
numeric = ["units", "unit_price", "unit_cost", "discount_rate", "shipping_estimate"]
features = categorical + numeric
train = orders[orders.order_date.lt("2025-10-01")]
test = orders[orders.order_date.ge("2025-11-01")].copy()
model = make_pipeline(
    ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), categorical)], remainder="passthrough"),
    RandomForestClassifier(n_estimators=180, min_samples_leaf=20, random_state=42, n_jobs=-1),
)
baseline = DummyClassifier(strategy="prior")
results = []
for name, estimator in [("Prevalence baseline", baseline), ("Random forest", model)]:
    estimator.fit(train[features], train.loss_order)
    scores = estimator.predict_proba(test[features])[:, 1]
    results.append((name, average_precision_score(test.loss_order, scores)))
test["loss_score"] = scores
review_count = int(np.ceil(.20 * len(test)))
queue = test.sort_values(["loss_score", "order_id"], ascending=[False, True]).head(review_count)
flagged = test.order_id.isin(queue.order_id)
ap = results[-1][1]
prevalence = test.loss_order.mean()
precision = precision_score(test.loss_order, flagged)
recall = recall_score(test.loss_order, flagged)
test[["order_id","order_date","loss_score","loss_order","profit"]].assign(flagged=flagged).to_csv(ROOT / "holdout_scores.csv", index=False)

sales, profit = orders[["net_sales","profit"]].sum()
worst = products.iloc[0]
best = products.iloc[-1]
worst_name = products.index[0]
best_name = products.index[-1]
losses = int(orders.loss_order.sum())
assert np.isclose(monthly.profit.sum(), profit) and np.isclose(products.net_sales.sum(), sales)

fig = plt.figure(figsize=(13, 8), facecolor="#101925")
fg, muted, teal, red = "#eff5fb", "#a8bacb", "#54d4b0", "#ff846f"
fig.text(.07,.92,"E-commerce profit analysis", color=fg, fontsize=30, weight="bold")
fig.text(.07,.875,"2025  •  Simulated transaction data  •  USD", color=muted, fontsize=12)
for x, label, value in zip([.07,.31,.55,.77], ["NET SALES","CONTRIBUTION PROFIT","CONTRIBUTION MARGIN","LOSS-MAKING ORDERS"],
                           [f"${sales/1000:,.1f}k",f"${profit/1000:,.1f}k",f"{profit/sales:.1%}",f"{losses/n:.1%}"]):
    fig.text(x,.815,label,color=muted,fontsize=10)
    fig.text(x,.755,value,color=fg,fontsize=26,weight="bold")
ax = fig.add_axes([.10,.26,.39,.40], facecolor="#101925")
bx = fig.add_axes([.67,.26,.27,.40], facecolor="#101925")
for axis in (ax,bx):
    axis.spines[:].set_visible(False)
    axis.tick_params(colors=muted, length=0, pad=7)
    axis.set_axisbelow(True)
money = FuncFormatter(lambda value, _: f"${value/1000:,.0f}k")
ax.grid(axis="y", color="#263749")
ax.plot(range(12), monthly.net_sales, color="#7eaeff", lw=2.6, label="Net sales")
ax.plot(range(12), monthly.profit, color=teal, lw=2.6, label="Contribution profit")
ax.axhline(0,color="#52677b",lw=.8)
ax.set_xticks([0,2,4,6,8,11], ["Jan","Mar","May","Jul","Sep","Dec"])
ax.yaxis.set_major_formatter(money)
ax.set_title("Monthly net sales and profit",loc="left",color=fg,pad=16,fontsize=15)
ax.legend(frameon=False,labelcolor=fg,loc="center left")
bx.grid(axis="x", color="#263749")
bx.barh(products.index,products.profit,color=np.where(products.profit>=0,teal,red))
bx.axvline(0,color="#7b8fa1",lw=.8)
bx.xaxis.set_major_formatter(money)
bx.set_title("Contribution profit by product",loc="right",color=fg,pad=16,fontsize=15)
fig.text(.07,.135,"CHECKOUT LOSS-RISK MODEL",fontsize=10,color=muted)
fig.text(.07,.09,f"Average precision {ap:.2f}  •  Baseline {prevalence:.2f}  •  Top 20% of scores captured {recall:.0%} of loss orders",color=fg,fontsize=13)
fig.savefig(ROOT.parent / "ecommerce-profit-dashboard.png",dpi=155,facecolor=fig.get_facecolor())
plt.close(fig)

case = f"""# E-commerce Profit Analysis | Python & Machine Learning

## Client question
Which products generate sales but lose money after discounts, returns, shipping and fees? Can checkout data flag orders for margin review?

## Results from the simulated store
- Across {n:,} orders, net sales were ${sales:,.0f} and contribution profit was ${profit:,.0f}, for a {profit/sales:.1%} contribution margin. {losses:,} orders had negative contribution profit.
- {worst_name} generated ${worst.net_sales:,.0f} in net sales and recorded a contribution loss of ${abs(worst.profit):,.0f} ({worst.margin:.1%} margin). Review discount limits and shipping costs for this product first.
- {best_name} contributed ${best.profit:,.0f} at a {best.margin:.1%} margin. Use it as a comparison when reviewing the assortment.

## Machine learning
A random forest predicted whether an order would finish with negative contribution profit. It used checkout inputs only, including the shipping estimate. Realized shipping, refunds and return status were excluded from features. Training used January–September ({len(train):,} orders), October was excluded to simulate a 30-day return-label maturity gap, and November–December formed the holdout ({len(test):,} orders). The synthetic data assigns final outcomes directly and does not contain return timestamps.

Holdout average precision was **{ap:.3f}** versus **{prevalence:.3f}** for the class-prevalence baseline. Reviewing the top {review_count:,} scored orders (about 20% of the holdout) gave **{precision:.1%} precision** and captured **{recall:.1%} of loss orders**. This is a retrospective ranking demo on simulated data. Performance on real orders remains untested.

## Accounting assumptions
Each order contains one product and may contain multiple units. Simulated returns refund the full discounted sale. Restockable returns reverse merchandise cost. Original shipping and payment or marketplace fees are retained, and return shipping is charged to the store. Contribution profit excludes tax, marketing, overhead and inventory carrying costs.

## Upwork description
Built a Python workflow that turns raw e-commerce order exports into a product profitability dashboard. Removed duplicate orders, standardized channel labels, and calculated contribution profit after discounts, refunds, merchandise costs, shipping, and fees. Trained and evaluated a checkout loss-risk model using a chronological holdout. The portfolio demo uses simulated data.
"""
(ROOT / "CASE-STUDY.md").write_text(case, encoding="utf-8")
print(case)
