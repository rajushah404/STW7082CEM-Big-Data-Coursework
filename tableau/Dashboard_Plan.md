# Tableau dashboard plan

All analysis and aggregations are produced in PySpark. Build the visual sheets and dashboards in Tableau using the CSV outputs listed below; do not recreate the analysis in another tool.

## 1. Delivery Operations

- **Shipping-mode comparison:** horizontal bars for late-delivery rate from `results/tables/06_shipping_mode_performance.csv`; show order counts in labels or tooltips. Include a note that the shipping modes have different scheduled delivery times and the chart is descriptive.
- **Monthly risk trend:** line chart from `results/tables/09_monthly_delivery_performance.csv`, with order count in the tooltip.
- **Regional bottlenecks:** horizontal bars from `results/tables/08_region_performance.csv`, sorted by late-delivery rate and labeled with order counts. Keep low-volume regions visible in the tooltip.
- **Market comparison:** compact bars from `results/tables/07_market_performance.csv`.

## 2. Product Profitability

- **Category sales and estimated item profit:** bars from `results/tables/10_category_profitability.csv`.
- **Weighted profit ratio:** a separate dot or bar view from the same source.
- Clearly label estimated item profit as `Order Item Total × Order Item Profit Ratio`; it is a derived estimate, not a supplied profit-dollar field.

## 3. Customer Segments and Model Results

- **Customer-history segments:** compare the two selected clusters using `results/tables/12_customer_cluster_profiles.csv`; show prior order count and historical order value, quantity, and discount rate.
- **Model comparison:** compare accuracy, weighted F1, and ROC-AUC from `results/tables/13_classifier_metrics.csv`.
- **Confusion matrix:** use `results/tables/14_model_confusion_matrix.csv`; include actual and predicted class labels.
- **Prediction exploration:** use `results/tables/17_test_predictions.csv` with a model filter. Show late-risk probability by shipping mode or region, and label this as the latest-period test set.

## Presentation notes

- Use late-delivery rate rather than raw late counts when comparing groups of different sizes; always show order counts as context.
- Use consistent colors for late and on-time classes across sheets.
- State that the model holdout is chronological and that the results describe this dataset, not a causal effect of shipping mode or a guarantee of future performance.
- Capture the required setup and experiment screenshots in `evidence/` from the actual desktop, with the device/user ID visible as specified in the coursework brief.
