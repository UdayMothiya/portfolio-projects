# E-commerce Profit Analysis | Python & Machine Learning

## Client question
Which products generate sales but lose money after discounts, returns, shipping and fees? Can checkout data flag orders for margin review?

## Results from the simulated store
- Across 10,000 orders, net sales were $510,869 and contribution profit was $30,969, for a 6.1% contribution margin. 3,022 orders had negative contribution profit.
- Adjustable dumbbell generated $132,116 in net sales and recorded a contribution loss of $23,083 (-17.5% margin). Review discount limits and shipping costs for this product first.
- Throw blanket contributed $16,896 at a 29.1% margin. Use it as a comparison when reviewing the assortment.

## Machine learning
A random forest predicted whether an order would finish with negative contribution profit. It used checkout inputs only, including the shipping estimate. Realized shipping, refunds and return status were excluded from features. Training used January–September (7,429 orders), October was excluded to simulate a 30-day return-label maturity gap, and November–December formed the holdout (1,705 orders). The synthetic data assigns final outcomes directly and does not contain return timestamps.

Holdout average precision was **0.899** versus **0.432** for the class-prevalence baseline. Reviewing the top 341 scored orders (about 20% of the holdout) gave **97.7% precision** and captured **45.2% of loss orders**. This is a retrospective ranking demo on simulated data. Performance on real orders remains untested.

## Accounting assumptions
Each order contains one product and may contain multiple units. Simulated returns refund the full discounted sale. Restockable returns reverse merchandise cost. Original shipping and payment or marketplace fees are retained, and return shipping is charged to the store. Contribution profit excludes tax, marketing, overhead and inventory carrying costs.

## Upwork description
Built a Python workflow that turns raw e-commerce order exports into a product profitability dashboard. Removed duplicate orders, standardized channel labels, and calculated contribution profit after discounts, refunds, merchandise costs, shipping, and fees. Trained and evaluated a checkout loss-risk model using a chronological holdout. The portfolio demo uses simulated data.
