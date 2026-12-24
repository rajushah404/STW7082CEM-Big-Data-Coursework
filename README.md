# DataCo Supply Chain Assignment

## Project status
- Dataset source: Kaggle, DataCo Smart Supply Chain for Big Data Analysis.
- Dataset page: https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
- Direct file download: https://www.kaggle.com/api/v1/datasets/download/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis/DataCoSupplyChainDataset.csv
- Downloaded archive: `DataCo_Kaggle_Dataset.zip` (extracted; archive removed from the workspace, re-download from the link above if needed).
- Main file: `data/raw/DataCoSupplyChainDataset.csv`.
- Data dictionary: `data/raw/DescriptionDataCoSupplyChain.csv`.
- Source CSV encoding: ISO-8859-1 / Latin-1.
- Initial file check: 180,519 data rows, 53 columns, all rows contain 53 fields.
- Blank-value scan: `Product Description` is blank in all 180,519 rows; `Order Zipcode` is blank in 155,679; `Customer Lname` is blank in 8; `Customer Zipcode` is blank in 3.
- SHA-256 of the extracted source CSV: `fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6`.
- Initial target count: 81,542 on-time-risk rows and 98,977 late-risk rows (about 45.2% / 54.8%), so the proposal's “roughly balanced” description should be updated in the report.
- Leakage check: every `Late_delivery_risk = 1` row has `Delivery Status = Late delivery`, and the target agrees with `Days for shipping (real) > Days for shipment (scheduled)` for 176,096 of 180,519 rows. These post-shipment fields must not be model predictors.
- Shipping modes: Standard Class 107,752; Second Class 35,216; First Class 27,814; Same Day 9,737.
- The initial PySpark profile has been run. Its grouped CSV outputs are in `results/tables/`.
- Cleaning result: 180,519 rows remain; no exact duplicate rows were found; all order timestamps parsed; all target labels are valid. The cleaned table retains 44/53 source columns (83.02%) plus three derived order-time fields.
- Order-level check: 180,519 item rows represent 65,752 orders; target and shipping mode are consistent across item rows within each order.
- In the order-level Spark SQL summary, late-risk rates range from 38.13% for Standard Class to 95.27% for First Class. Scheduled delivery is also different by mode, so this is an association, not evidence that the shipping mode causes the outcome.
- Market-level rates are relatively close (54.13% to 55.30%). The highest regional rate is Central Africa (57.55%, 556 orders); regional rates should be read with their order counts.
- Category profitability uses the explicitly derived estimate `Order Item Total × Order Item Profit Ratio`; it is not presented as an original dataset profit field.
- Predictive unit is one order, not one item row. The chronological holdout contains 13,151 of 65,752 orders; the training cutoff is 2017-07-09 22:53. Labels and customer-history features are computed at order level, and every customer-history value uses only earlier orders.
- The latest-period test set contains 5,923 on-time-risk and 7,228 late-risk orders. Majority-class accuracy is 54.96%.
- K-Means selected `k=2` (silhouette 0.7117) from candidates 2–6. The clusters mainly separate orders with little/no purchase history from orders with stronger prior purchase histories; the cluster profile table is in `results/tables/12_customer_cluster_profiles.csv`.
- On the untouched chronological test period, Logistic Regression reached 69.88% accuracy and 0.733 ROC-AUC; Random Forest reached 71.67% accuracy and 0.756 ROC-AUC. Random Forest performs better on these measures, but this is a single historical holdout and not a causal result.
- Random Forest identified 4,321 of 7,228 late-risk test orders (59.78% recall) and missed 2,907. A decision threshold for operational use would depend on the relative cost of missed delays and false alerts.
- Random Forest's largest feature importances are scheduled shipping days and shipping mode. These are order-time fields; the importance values describe predictive association, not causal effects.

The archive also contains `tokenized_access_logs.csv`; it is outside the proposal scope and will not be merged into this analysis.

## Workspace
- `data/raw/` Original downloaded files; do not edit.
- `data/processed/` Reproducibly cleaned or transformed outputs.
- `scripts/` Reusable PySpark scripts and PowerShell launchers.
- `results/tables/` Metrics and aggregated outputs for Tableau.
- `results/models/` Model run log.
- `tableau/` Packaged Tableau workbook (`DataCo_Supply_Chain_Dashboards.twbx`) and dashboard plan.
- `evidence/` Software and run screenshots used in the report appendix.
- `report/` Final report source (`Raju_Shah_260026.tex`), its PDF, the logo and the pipeline figure.
- `tools/` Project-local Java 17 runtime and the Tectonic LaTeX engine.
- `.venv/` Isolated Python environment with PySpark 3.5.6.

## Setup after cloning
The dataset, Python environment and bundled tools are not stored in git (see `.gitignore`). To recreate them on Windows:
1. Download `DataCoSupplyChainDataset.csv` from the direct link above and place it, unchanged, in `data/raw/`. The data dictionary `DescriptionDataCoSupplyChain.csv` is already included.
2. Create the Python environment: `py -3.12 -m venv .venv`, then `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Extract an OpenJDK 17 runtime (Eclipse Temurin 17.0.21+2 JRE was used) to `tools\jdk-17.0.21.1+2-jre\`.
4. Optional, to rebuild the report PDF: download Tectonic (https://tectonic-typesetting.github.io) into `tools\tectonic\`.
5. Run the scripts in order (see the report's Appendix A). `scripts/02_clean_data.py` recreates `data/processed/DataCoSupplyChain_Cleaned.csv`.

Live dashboards: https://public.tableau.com/app/profile/raju.shah8662/viz/DataCo_Supply_Chain_Dashboards/1DeliveryOperations

## Building the report
From `report/`, run `..\tools\tectonic\tectonic.exe -X compile Raju_Shah_260026.tex`. Images are read from `report/` and `evidence/`; the code appendix is read directly from `scripts/` and `requirements.txt`.

## Important checks before modelling
- Read the CSV with ISO-8859-1 encoding.
- Preserve at least 43 of the 53 original columns, as required by the coursework brief.
- Exclude post-shipment fields from order-time prediction and check the target relationship for leakage.
- Split data before fitting encoders, scalers, clusters, or other learned transformations.
- Run the initial profile in Windows PowerShell with `scripts/run_data_profile.ps1`.
- Run the cleaning pipeline with `scripts/run_clean_data.ps1`. It retains 44 original columns (83.02%) and adds the proposal's order month, weekday, and hour features. The source CSV remains untouched.
- Run proposal-aligned Spark SQL analysis with `scripts/run_project_spark.ps1 -ScriptName 03_spark_sql_eda.py`. It exports order-level delivery rates and item-level category profitability for Tableau.
- Run point-in-time customer clustering and the MLlib models with `scripts/run_project_spark.ps1 -ScriptName 04_customer_clustering_and_models.py`. The model holdout is the latest 20% of orders chronologically; this improves the proposed random split for the order-time prediction goal. Customer history and segments use prior orders only, and clustering is fitted on the training period.
- The launcher temporarily maps the project to a short drive path because the parent folder name contains a space.
- Tableau worksheet and dashboard guidance is in `tableau/Dashboard_Plan.md`; analytical CSVs are ready in `results/tables/`.
