"""Spark SQL exploratory analysis on the cleaned DataCo table."""

import csv
import json
from pathlib import Path

from pyspark.sql import SparkSession


ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "DataCoSupplyChain_Cleaned.csv"
TABLES = ROOT / "results" / "tables"
SUMMARY = TABLES / "06_eda_summary.json"


def export_csv(frame, name: str) -> None:
    destination = TABLES / f"{name}.csv"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(frame.columns)
        writer.writerows(row for row in frame.toLocalIterator())
    print(f"CSV output: {destination}")


def main() -> None:
    if not CLEAN.is_file():
        raise FileNotFoundError(f"Clean dataset not found: {CLEAN}")
    output_names = [
        "06_shipping_mode_performance.csv",
        "07_market_performance.csv",
        "08_region_performance.csv",
        "09_monthly_delivery_performance.csv",
        "10_category_profitability.csv",
    ]
    if SUMMARY.exists() or any((TABLES / name).exists() for name in output_names):
        raise FileExistsError("An EDA output already exists; preserve it before rerunning.")

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("DataCo Spark SQL EDA")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        data = (
            spark.read.option("header", "true")
            .option("encoding", "UTF-8")
            .option("inferSchema", "true")
            .csv(str(CLEAN))
        )
        data.createOrReplaceTempView("supply_chain")

        order_quality = spark.sql(
            """
            SELECT
                MAX(lines.order_line_rows) AS order_line_rows,
                COUNT(DISTINCT `Order Id`) AS distinct_orders,
                SUM(CASE WHEN target_values > 1 THEN 1 ELSE 0 END)
                    AS orders_with_mixed_target,
                SUM(CASE WHEN mode_values > 1 THEN 1 ELSE 0 END)
                    AS orders_with_mixed_shipping_mode
            FROM (
                SELECT
                    `Order Id`,
                    COUNT(DISTINCT `Late_delivery_risk`) AS target_values,
                    COUNT(DISTINCT `Shipping Mode`) AS mode_values
                FROM supply_chain
                GROUP BY `Order Id`
            ) checks
            CROSS JOIN (SELECT COUNT(*) AS order_line_rows FROM supply_chain) lines
            """
        ).first().asDict()

        if order_quality["orders_with_mixed_target"] != 0:
            raise ValueError("Late-risk labels differ within an order; investigate before modelling.")
        if order_quality["orders_with_mixed_shipping_mode"] != 0:
            raise ValueError("Shipping mode differs within an order; investigate before aggregation.")

        orders = spark.sql(
            """
            SELECT
                `Order Id` AS order_id,
                MIN(`Late_delivery_risk`) AS late_risk,
                MIN(`Shipping Mode`) AS shipping_mode,
                MIN(`Market`) AS market,
                MIN(`Order Region`) AS region,
                MIN(`Days for shipment (scheduled)`) AS scheduled_days,
                MIN(`order date (DateOrders)`) AS order_date
            FROM supply_chain
            GROUP BY `Order Id`
            """
        )
        orders.createOrReplaceTempView("orders")

        shipping = spark.sql(
            """
            SELECT
                shipping_mode,
                COUNT(*) AS orders,
                SUM(late_risk) AS late_orders,
                ROUND(AVG(CAST(late_risk AS DOUBLE)), 4) AS late_delivery_rate,
                ROUND(AVG(CAST(scheduled_days AS DOUBLE)), 2) AS mean_scheduled_days
            FROM orders
            GROUP BY shipping_mode
            ORDER BY late_delivery_rate DESC
            """
        )
        market = spark.sql(
            """
            SELECT
                market,
                COUNT(*) AS orders,
                SUM(late_risk) AS late_orders,
                ROUND(AVG(CAST(late_risk AS DOUBLE)), 4) AS late_delivery_rate
            FROM orders
            GROUP BY market
            ORDER BY late_delivery_rate DESC
            """
        )
        region = spark.sql(
            """
            SELECT
                region,
                COUNT(*) AS orders,
                SUM(late_risk) AS late_orders,
                ROUND(AVG(CAST(late_risk AS DOUBLE)), 4) AS late_delivery_rate
            FROM orders
            GROUP BY region
            ORDER BY late_delivery_rate DESC
            """
        )
        monthly = spark.sql(
            """
            WITH parsed AS (
                SELECT
                    late_risk,
                    TO_TIMESTAMP(order_date, 'M/d/yyyy H:mm') AS order_timestamp
                FROM orders
            )
            SELECT
                DATE_FORMAT(order_timestamp, 'yyyy-MM') AS year_month,
                COUNT(*) AS orders,
                SUM(late_risk) AS late_orders,
                ROUND(AVG(CAST(late_risk AS DOUBLE)), 4) AS late_delivery_rate
            FROM parsed
            WHERE order_timestamp IS NOT NULL
            GROUP BY DATE_FORMAT(order_timestamp, 'yyyy-MM')
            ORDER BY year_month
            """
        )
        category = spark.sql(
            """
            SELECT
                `Category Name` AS category,
                COUNT(DISTINCT `Order Item Id`) AS order_items,
                SUM(`Order Item Quantity`) AS units,
                ROUND(SUM(`Order Item Total`), 2) AS net_order_item_total,
                ROUND(
                    SUM(`Order Item Total` * `Order Item Profit Ratio`),
                    2
                ) AS estimated_item_profit,
                ROUND(
                    SUM(`Order Item Total` * `Order Item Profit Ratio`)
                    / NULLIF(SUM(`Order Item Total`), 0),
                    4
                ) AS weighted_profit_ratio
            FROM supply_chain
            GROUP BY `Category Name`
            ORDER BY estimated_item_profit DESC
            """
        )

        for title, frame in [
            ("Shipping mode performance", shipping),
            ("Market performance", market),
            ("Regional performance", region),
            ("Monthly delivery performance", monthly),
            ("Category profitability", category),
        ]:
            print(f"\n{title}:")
            frame.show(50, truncate=False)

        export_csv(shipping, "06_shipping_mode_performance")
        export_csv(market, "07_market_performance")
        export_csv(region, "08_region_performance")
        export_csv(monthly, "09_monthly_delivery_performance")
        export_csv(category, "10_category_profitability")

        order_quality["distinct_orders"] = int(order_quality["distinct_orders"])
        order_quality["order_line_rows"] = int(order_quality["order_line_rows"])
        order_quality["orders_with_mixed_target"] = int(
            order_quality["orders_with_mixed_target"]
        )
        order_quality["orders_with_mixed_shipping_mode"] = int(
            order_quality["orders_with_mixed_shipping_mode"]
        )
        SUMMARY.write_text(json.dumps(order_quality, indent=2), encoding="utf-8")
        print(f"Order-level checks: {SUMMARY}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
