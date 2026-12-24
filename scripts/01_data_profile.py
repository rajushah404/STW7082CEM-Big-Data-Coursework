"""Initial PySpark profile of the untouched DataCo source CSV."""

from pathlib import Path
import csv

from pyspark.sql import SparkSession, functions as F


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "DataCoSupplyChainDataset.csv"
TABLES = ROOT / "results" / "tables"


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
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("DataCo Initial Data Profile")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        data = (
            spark.read.option("header", "true")
            .option("encoding", "ISO-8859-1")
            .option("inferSchema", "true")
            .csv(str(SOURCE))
        )

        rows = data.count()
        columns = len(data.columns)
        print(f"Rows: {rows:,}")
        print(f"Columns: {columns}")
        print("Schema:")
        data.printSchema()

        risk = F.col("Late_delivery_risk").cast("int")
        target_counts = (
            data.groupBy("Late_delivery_risk")
            .count()
            .withColumn("share", F.col("count") / F.lit(rows))
            .orderBy("Late_delivery_risk")
        )
        print("Late-delivery risk distribution:")
        target_counts.show(truncate=False)
        export_csv(target_counts, "01_late_risk_distribution")

        status_counts = data.groupBy("Late_delivery_risk", "Delivery Status").count()
        print("Target versus post-shipment delivery status:")
        status_counts.orderBy("Late_delivery_risk", "Delivery Status").show(
            truncate=False
        )
        export_csv(status_counts, "02_target_vs_delivery_status")

        shipping_counts = data.groupBy("Shipping Mode").count().orderBy(
            F.desc("count")
        )
        print("Shipping-mode distribution:")
        shipping_counts.show(truncate=False)
        export_csv(shipping_counts, "03_shipping_mode_distribution")

        actual_exceeds_scheduled = F.when(
            F.col("Days for shipping (real)")
            > F.col("Days for shipment (scheduled)"),
            F.lit(1),
        ).otherwise(F.lit(0))
        match_count = data.where(risk == actual_exceeds_scheduled).count()
        print(
            "Target agreement with actual shipping days > scheduled days: "
            f"{match_count:,}/{rows:,} ({match_count / rows:.2%})"
        )

        if rows != 180_519 or columns != 53:
            raise ValueError(
                "The downloaded source does not match the expected 180,519 rows "
                "and 53 columns. Review the file before continuing."
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
