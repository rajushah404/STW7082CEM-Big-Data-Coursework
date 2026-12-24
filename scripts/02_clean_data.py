"""Clean the DataCo source with an explicit PySpark schema."""

import csv
import json
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "DataCoSupplyChainDataset.csv"
OUTPUT = ROOT / "data" / "processed" / "DataCoSupplyChain_Cleaned.csv"
SUMMARY = ROOT / "results" / "tables" / "05_cleaning_summary.json"
MISSING_REPORT = ROOT / "results" / "tables" / "04_missing_values_after_cleaning.csv"


STRING_COLUMNS = {
    "Type",
    "Delivery Status",
    "Category Name",
    "Customer City",
    "Customer Country",
    "Customer Email",
    "Customer Fname",
    "Customer Lname",
    "Customer Password",
    "Customer Segment",
    "Customer State",
    "Customer Street",
    "Department Name",
    "Market",
    "Order City",
    "Order Country",
    "order date (DateOrders)",
    "Order Region",
    "Order State",
    "Order Status",
    "Product Description",
    "Product Image",
    "Product Name",
    "shipping date (DateOrders)",
    "Shipping Mode",
}

INTEGER_COLUMNS = {
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Late_delivery_risk",
    "Category Id",
    "Customer Id",
    "Customer Zipcode",
    "Department Id",
    "Order Customer Id",
    "Order Id",
    "Order Item Cardprod Id",
    "Order Item Id",
    "Order Item Quantity",
    "Order Zipcode",
    "Product Card Id",
    "Product Category Id",
    "Product Status",
}

DOUBLE_COLUMNS = {
    "Benefit per order",
    "Sales per customer",
    "Latitude",
    "Longitude",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Product Price",
}

EXPECTED_COLUMNS = [
    "Type",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Delivery Status",
    "Late_delivery_risk",
    "Category Id",
    "Category Name",
    "Customer City",
    "Customer Country",
    "Customer Email",
    "Customer Fname",
    "Customer Id",
    "Customer Lname",
    "Customer Password",
    "Customer Segment",
    "Customer State",
    "Customer Street",
    "Customer Zipcode",
    "Department Id",
    "Department Name",
    "Latitude",
    "Longitude",
    "Market",
    "Order City",
    "Order Country",
    "Order Customer Id",
    "order date (DateOrders)",
    "Order Id",
    "Order Item Cardprod Id",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Id",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Order Region",
    "Order State",
    "Order Status",
    "Order Zipcode",
    "Product Card Id",
    "Product Category Id",
    "Product Description",
    "Product Image",
    "Product Name",
    "Product Price",
    "Product Status",
    "shipping date (DateOrders)",
    "Shipping Mode",
]

DROP_COLUMNS = [
    "Days for shipping (real)",  # known only after shipment
    "Delivery Status",  # directly encodes the target after shipment
    "Order Status",  # not known at order placement
    "shipping date (DateOrders)",  # known only after shipment
    "Customer Email",  # masked/non-informative
    "Customer Password",  # masked/non-informative
    "Order Zipcode",  # mostly missing
    "Product Description",  # entirely empty
    "Product Image",  # URL values, not analytic features
]


def build_schema() -> StructType:
    fields = []
    for name in EXPECTED_COLUMNS:
        if name in STRING_COLUMNS:
            data_type = StringType()
        elif name in INTEGER_COLUMNS:
            data_type = IntegerType()
        elif name in DOUBLE_COLUMNS:
            data_type = DoubleType()
        else:
            raise ValueError(f"No explicit schema type defined for {name!r}")
        fields.append(StructField(name, data_type, nullable=True))
    return StructType(fields)


def save_csv(frame, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite {destination}; move the prior output first."
        )
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(frame.columns)
        writer.writerows(row for row in frame.toLocalIterator())


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")
    if SUMMARY.exists() or MISSING_REPORT.exists():
        raise FileExistsError(
            "A cleaning summary output already exists. Preserve it or move it before rerunning."
        )

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("DataCo Cleaning")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        data = (
            spark.read.schema(build_schema())
            .option("header", "true")
            .option("encoding", "ISO-8859-1")
            .option("mode", "FAILFAST")
            .csv(str(SOURCE))
        )

        source_rows = data.count()
        source_columns = len(data.columns)
        if data.columns != EXPECTED_COLUMNS:
            raise ValueError("CSV header differs from the expected DataCo columns.")
        if source_columns != 53:
            raise ValueError(f"Expected 53 source columns, found {source_columns}.")

        exact_duplicates = source_rows - data.dropDuplicates().count()
        cleaned = data.dropDuplicates()

        for name in STRING_COLUMNS - set(DROP_COLUMNS):
            cleaned = cleaned.withColumn(
                name,
                F.when(F.trim(F.col(name)) == "", F.lit(None).cast(StringType()))
                .otherwise(F.trim(F.col(name))),
            )

        parsed_timestamp = F.coalesce(
            F.to_timestamp(F.col("order date (DateOrders)"), "M/d/yyyy H:mm"),
            F.to_timestamp(F.col("order date (DateOrders)"), "M/d/yyyy H:mm:ss"),
        )
        invalid_dates = cleaned.where(
            F.col("order date (DateOrders)").isNotNull() & parsed_timestamp.isNull()
        ).count()
        if invalid_dates:
            raise ValueError(
                f"Could not parse {invalid_dates} order timestamps; inspect formats first."
            )

        cleaned = (
            cleaned.withColumn("order_month", F.month(parsed_timestamp).cast(IntegerType()))
            .withColumn("order_weekday", F.dayofweek(parsed_timestamp).cast(IntegerType()))
            .withColumn("order_hour", F.hour(parsed_timestamp).cast(IntegerType()))
            .drop(*DROP_COLUMNS)
        )

        invalid_targets = cleaned.where(
            F.col("Late_delivery_risk").isNull()
            | (~F.col("Late_delivery_risk").isin(0, 1))
        ).count()
        if invalid_targets:
            raise ValueError(f"Found {invalid_targets} missing or invalid target labels.")

        retained_original_columns = [
            name for name in cleaned.columns if name in EXPECTED_COLUMNS
        ]
        retained_count = len(retained_original_columns)
        retention = retained_count / source_columns
        if retained_count < 43 or retention < 0.80:
            raise ValueError(
                f"Only {retained_count}/{source_columns} original columns remain; "
                "the coursework minimum is 80%."
            )

        clean_rows = cleaned.count()
        missing_expressions = [
            F.sum(
                F.when(
                    F.col(name).isNull()
                    | (F.trim(F.col(name).cast(StringType())) == ""),
                    F.lit(1),
                ).otherwise(F.lit(0))
            ).cast("long").alias(name)
            for name in cleaned.columns
        ]
        missing_row = cleaned.agg(*missing_expressions).first().asDict()
        if OUTPUT.exists():
            existing = (
                spark.read.option("header", "true")
                .option("encoding", "UTF-8")
                .option("inferSchema", "false")
                .csv(str(OUTPUT))
            )
            if existing.columns != cleaned.columns or existing.count() != clean_rows:
                raise ValueError(
                    "An existing cleaned CSV does not match this pipeline output; "
                    "preserve it and resolve the difference before continuing."
                )
            print(f"Keeping validated existing clean dataset: {OUTPUT}")
        else:
            save_csv(cleaned, OUTPUT)

        with MISSING_REPORT.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["column", "missing_values"])
            writer.writerows(
                (name, int(count or 0))
                for name, count in sorted(
                    missing_row.items(), key=lambda item: (-int(item[1] or 0), item[0])
                )
            )

        summary = {
            "source_rows": source_rows,
            "cleaned_rows": clean_rows,
            "exact_duplicate_rows_removed": exact_duplicates,
            "source_columns": source_columns,
            "retained_original_columns": retained_count,
            "original_column_retention_percent": round(retention * 100, 2),
            "dropped_columns": DROP_COLUMNS,
            "engineered_columns": ["order_month", "order_weekday", "order_hour"],
            "unparseable_order_timestamps": invalid_dates,
            "missing_or_invalid_target_rows": invalid_targets,
            "target_counts": {
                str(row["Late_delivery_risk"]): row["count"]
                for row in cleaned.groupBy("Late_delivery_risk").count().collect()
            },
            "schema_types": {
                field.name: field.dataType.simpleString()
                for field in cleaned.schema.fields
            },
        }
        SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Source rows: {source_rows:,}")
        print(f"Exact duplicate rows removed: {exact_duplicates:,}")
        print(
            f"Rows retained: {clean_rows:,}; original columns retained: "
            f"{retained_count}/{source_columns} ({retention:.1%})"
        )
        print(f"Clean dataset: {OUTPUT}")
        print(f"Missing-value report: {MISSING_REPORT}")
        print(f"Cleaning summary: {SUMMARY}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
