"""Third classifier (Gradient-Boosted Trees) and a local Spark scaling test.

Part A re-creates exactly the same order-level table, chronological split and
training-only K-Means segments as script 04 (same seeds and functions), then
trains and evaluates an MLlib GBTClassifier on the same untouched test period.

Part B measures how the same PySpark workload behaves when Spark is given
1, 2, 4 and all local CPU cores. It is a single-machine test: it shows how Spark
parallelises work across cores, not how a multi-node cluster would perform.
"""

import csv
import importlib.util
import json
import os
import time
from pathlib import Path

from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, Window, functions as F


ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "DataCoSupplyChain_Cleaned.csv"
TABLES = ROOT / "results" / "tables"

# Re-use the feature lists and helper functions from script 04 so that the
# third model is trained on exactly the same inputs as the first two.
_spec = importlib.util.spec_from_file_location(
    "models04", Path(__file__).with_name("04_customer_clustering_and_models.py")
)
models04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models04)

CLUSTER_FEATURES = models04.CLUSTER_FEATURES
NUMERIC_FEATURES = models04.NUMERIC_FEATURES
CATEGORICAL_FEATURES = models04.CATEGORICAL_FEATURES

OUTPUTS = [
    "18_gbt_metrics.csv",
    "19_gbt_confusion_matrix.csv",
    "20_gbt_feature_importance.csv",
    "21_spark_core_scaling.csv",
    "22_all_model_metrics_long.csv",
    "23_all_confusion_matrices.csv",
    "24_top_feature_importance.csv",
]
REQUIRED_INPUTS = [
    "13_classifier_metrics.csv",
    "14_model_confusion_matrix.csv",
    "16_random_forest_importance.csv",
]


def write_records(records, destination: Path, fieldnames) -> None:
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"CSV output: {destination}")


def build_session(master: str, app_name: str) -> SparkSession:
    spark = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "24")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_clean(spark):
    return (
        spark.read.option("header", "true")
        .option("encoding", "UTF-8")
        .option("inferSchema", "true")
        .csv(str(CLEAN))
    )


def prepare_train_test(spark):
    """Same order table, chronological 80/20 split and segments as script 04."""
    orders = models04.order_level_table(read_clean(spark))
    total_orders = orders.count()
    cutoff_count = max(1, int(total_orders * 0.80))
    cutoff_timestamp = (
        orders.orderBy("order_timestamp", "order_id")
        .limit(cutoff_count)
        .agg(F.max("order_timestamp").alias("cutoff_timestamp"))
        .first()["cutoff_timestamp"]
    )
    history_window = (
        Window.partitionBy("customer_id")
        .orderBy("order_timestamp", "order_id")
        .rowsBetween(Window.unboundedPreceding, -1)
    )
    orders = (
        orders.withColumn(
            "history_order_count",
            F.count("order_id").over(history_window).cast("double"),
        )
        .withColumn(
            "history_avg_order_value",
            F.coalesce(F.avg("order_value").over(history_window), F.lit(0.0)),
        )
        .withColumn(
            "history_avg_quantity",
            F.coalesce(F.avg("total_quantity").over(history_window), F.lit(0.0)),
        )
        .withColumn(
            "history_avg_discount_rate",
            F.coalesce(F.avg("avg_discount_rate").over(history_window), F.lit(0.0)),
        )
    ).cache()
    train_raw = orders.where(F.col("order_timestamp") <= F.lit(cutoff_timestamp)).cache()
    test_raw = orders.where(F.col("order_timestamp") > F.lit(cutoff_timestamp)).cache()

    assembler = VectorAssembler(
        inputCols=CLUSTER_FEATURES, outputCol="cluster_unscaled", handleInvalid="error"
    )
    train_vectors = assembler.transform(train_raw)
    scaler = StandardScaler(
        inputCol="cluster_unscaled",
        outputCol="cluster_features",
        withMean=True,
        withStd=True,
    ).fit(train_vectors)
    train_scaled = scaler.transform(train_vectors)
    test_scaled = scaler.transform(assembler.transform(test_raw))

    evaluator = ClusteringEvaluator(
        featuresCol="cluster_features", predictionCol="prediction", metricName="silhouette"
    )
    best = None
    for k in range(2, 7):
        kmeans = KMeans(
            k=k,
            seed=42,
            maxIter=30,
            featuresCol="cluster_features",
            predictionCol="customer_cluster",
        ).fit(train_scaled)
        score = evaluator.evaluate(
            kmeans.transform(train_scaled).withColumnRenamed("customer_cluster", "prediction")
        )
        if best is None or score > best[0]:
            best = (score, kmeans, k)
    _, kmeans, best_k = best

    def model_frame(raw, scaled):
        segments = kmeans.transform(scaled).select("order_id", "customer_cluster")
        return (
            raw.join(segments, "order_id")
            .withColumn("customer_cluster", F.col("customer_cluster").cast("string"))
            .select("order_id", "label", *CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
            .repartition(8)
            .localCheckpoint(eager=True)
        )

    train = model_frame(train_raw, train_scaled)
    test = model_frame(test_raw, test_scaled)
    print(
        f"Chronological split: train={train.count():,}; test={test.count():,}; "
        f"cutoff={cutoff_timestamp}; selected k={best_k}"
    )
    return train, test


def part_a_gbt() -> None:
    spark = build_session("local[*]", "DataCo Gradient-Boosted Trees")
    try:
        train, test = prepare_train_test(spark)
        gbt = GBTClassifier(labelCol="label", featuresCol="features", seed=42)
        grid = (
            ParamGridBuilder()
            .addGrid(gbt.maxDepth, [4, 6])
            .addGrid(gbt.maxIter, [40])
            .addGrid(gbt.stepSize, [0.1])
            .build()
        )
        auc = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        )
        started = time.perf_counter()
        fitted = CrossValidator(
            estimator=models04.make_pipeline(gbt, "GBT"),
            estimatorParamMaps=grid,
            evaluator=auc,
            numFolds=3,
            seed=42,
            parallelism=2,
        ).fit(train)
        training_seconds = time.perf_counter() - started

        predictions = fitted.bestModel.transform(test).cache()
        metrics = {"model": "Gradient-Boosted Trees"}
        for name in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]:
            metrics[name] = MulticlassClassificationEvaluator(
                labelCol="label", predictionCol="prediction", metricName=name
            ).evaluate(predictions)
        metrics["roc_auc"] = auc.evaluate(predictions)
        best_model = fitted.bestModel.stages[-1]
        metrics["best_max_depth"] = int(best_model.getMaxDepth())
        metrics["best_max_iter"] = int(best_model.getMaxIter())
        metrics["cv_training_seconds"] = round(training_seconds, 1)
        write_records([metrics], TABLES / "18_gbt_metrics.csv", list(metrics.keys()))

        confusion = [
            {
                "model": "Gradient-Boosted Trees",
                "label": row["label"],
                "prediction": row["prediction"],
                "count": row["count"],
            }
            for row in predictions.groupBy("label", "prediction")
            .count()
            .orderBy("label", "prediction")
            .collect()
        ]
        write_records(
            confusion,
            TABLES / "19_gbt_confusion_matrix.csv",
            ["model", "label", "prediction", "count"],
        )

        attributes = predictions.schema["features"].metadata.get("ml_attr", {}).get("attrs", {})
        names = {
            int(item["idx"]): item.get("name", f"feature_{item['idx']}")
            for group in attributes.values()
            for item in group
        }
        importance = [
            {"feature": names.get(i, f"feature_{i}"), "importance": value}
            for i, value in enumerate(best_model.featureImportances.toArray().tolist())
        ]
        importance.sort(key=lambda row: row["importance"], reverse=True)
        write_records(
            importance,
            TABLES / "20_gbt_feature_importance.csv",
            ["feature", "importance"],
        )
        print(json.dumps(metrics, indent=2))
        write_tableau_model_tables(spark)
    finally:
        spark.stop()


def write_spark_csv(frame, destination: Path) -> None:
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(frame.columns)
        writer.writerows(frame.toLocalIterator())
    print(f"CSV output: {destination}")


def write_tableau_model_tables(spark) -> None:
    """Combine the three models' outputs into tidy tables for Tableau (Spark only)."""

    def read(name):
        return (
            spark.read.option("header", "true")
            .option("inferSchema", "true")
            .csv(str(TABLES / name))
        )

    metric_columns = ["accuracy", "f1", "weightedPrecision", "weightedRecall", "roc_auc"]
    metrics = read("13_classifier_metrics.csv").select("model", *metric_columns).unionByName(
        read("18_gbt_metrics.csv").select("model", *metric_columns)
    )

    confusion = read("14_model_confusion_matrix.csv").unionByName(
        read("19_gbt_confusion_matrix.csv")
    )
    late_recall = (
        confusion.where(F.col("label") == 1.0)
        .groupBy("model")
        .agg(
            (
                F.sum(F.when(F.col("prediction") == 1.0, F.col("count")).otherwise(0))
                / F.sum("count")
            ).alias("value")
        )
        .withColumn("metric", F.lit("Late-class recall"))
    )
    stack = ", ".join(f"'{name}', `{name}`" for name in metric_columns)
    long_metrics = (
        metrics.selectExpr("model", f"stack({len(metric_columns)}, {stack}) as (metric, value)")
        .replace(
            {
                "accuracy": "Accuracy",
                "f1": "F1 (weighted)",
                "weightedPrecision": "Precision (weighted)",
                "weightedRecall": "Recall (weighted)",
                "roc_auc": "ROC-AUC",
            },
            subset=["metric"],
        )
        .unionByName(late_recall.select("model", "metric", "value"))
        .withColumn("value", F.round("value", 4))
        .orderBy("model", "metric")
    )
    write_spark_csv(long_metrics, TABLES / "22_all_model_metrics_long.csv")

    labelled_confusion = (
        confusion.withColumn(
            "actual",
            F.when(F.col("label") == 1.0, "Actual: Late").otherwise("Actual: On time"),
        )
        .withColumn(
            "predicted",
            F.when(F.col("prediction") == 1.0, "Predicted: Late").otherwise(
                "Predicted: On time"
            ),
        )
        .select("model", "actual", "predicted", "count")
        .orderBy("model", "actual", "predicted")
    )
    write_spark_csv(labelled_confusion, TABLES / "23_all_confusion_matrices.csv")

    # Readable feature names: "<Model>_<i>_ohe_<value>" -> "<categorical feature> = <value>".
    mapping = F.create_map(
        *[item for i, name in enumerate(CATEGORICAL_FEATURES) for item in (F.lit(str(i)), F.lit(name))]
    )
    pattern = r"^[A-Za-z]+_(\d+)_ohe_(.*)$"

    def readable(frame, model_name):
        index = F.regexp_extract("feature", pattern, 1)
        return (
            frame.withColumn(
                "feature",
                F.when(
                    index != "",
                    F.concat(mapping[index], F.lit(" = "), F.regexp_extract("feature", pattern, 2)),
                ).otherwise(F.col("feature")),
            )
            .withColumn("model", F.lit(model_name))
            .orderBy(F.desc("importance"))
            .limit(12)
            .withColumn("importance", F.round("importance", 4))
        )

    importance = readable(read("16_random_forest_importance.csv"), "Random Forest").unionByName(
        readable(read("20_gbt_feature_importance.csv"), "Gradient-Boosted Trees")
    )
    write_spark_csv(
        importance.select("model", "feature", "importance"),
        TABLES / "24_top_feature_importance.csv",
    )


def timed_workload(spark):
    """Read -> order-level aggregation -> Spark SQL summary -> Logistic Regression fit."""
    timings = {}

    started = time.perf_counter()
    data = read_clean(spark).cache()
    rows = data.count()
    timings["read_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    orders = models04.order_level_table(data).cache()
    orders.count()
    orders.createOrReplaceTempView("orders")
    spark.sql(
        "SELECT `Shipping Mode`, `Order Region`, COUNT(*) AS orders, AVG(label) AS late_rate "
        "FROM orders GROUP BY `Shipping Mode`, `Order Region`"
    ).collect()
    timings["aggregate_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    numeric = [c for c in NUMERIC_FEATURES if not c.startswith("history_")]
    features = VectorAssembler(
        inputCols=numeric, outputCol="features", handleInvalid="skip"
    ).transform(orders)
    LogisticRegression(labelCol="label", featuresCol="features", maxIter=60).fit(features)
    timings["model_fit_seconds"] = time.perf_counter() - started

    data.unpersist()
    orders.unpersist()
    return rows, timings


def part_b_scaling() -> None:
    available = os.cpu_count() or 1
    core_settings = sorted({c for c in [1, 2, 4] if c <= available} | {available})
    records = []
    for cores in core_settings:
        spark = build_session(f"local[{cores}]", f"DataCo scaling test ({cores} cores)")
        try:
            timed_workload(spark)  # warm-up run (JVM start-up, file cache)
            rows, timings = timed_workload(spark)
        finally:
            spark.stop()
        total = sum(timings.values())
        record = {
            "cores": cores,
            "input_rows": rows,
            **{key: round(value, 2) for key, value in timings.items()},
            "total_seconds": round(total, 2),
        }
        records.append(record)
        print(f"local[{cores}]: total {total:.2f}s {timings}")

    baseline = records[0]["total_seconds"]
    for record in records:
        record["speedup_vs_1_core"] = round(baseline / record["total_seconds"], 2)
    write_records(records, TABLES / "21_spark_core_scaling.csv", list(records[0].keys()))


def main() -> None:
    if not CLEAN.is_file():
        raise FileNotFoundError(f"Clean dataset not found: {CLEAN}")
    existing = [name for name in OUTPUTS if (TABLES / name).exists()]
    if existing:
        raise FileExistsError(f"Outputs already exist; preserve them before rerunning: {existing}")
    missing = [name for name in REQUIRED_INPUTS if not (TABLES / name).exists()]
    if missing:
        raise FileNotFoundError(f"Run script 04 first; missing: {missing}")
    part_a_gbt()
    part_b_scaling()
    print("Script 05 completed successfully.")


if __name__ == "__main__":
    main()
