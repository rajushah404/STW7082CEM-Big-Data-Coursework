"""Point-in-time customer clustering and order-level MLlib models."""

import csv
import json
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import (
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, Window, functions as F


ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "DataCoSupplyChain_Cleaned.csv"
TABLES = ROOT / "results" / "tables"
MODELS = ROOT / "results" / "models"
MODEL_SUMMARY = TABLES / "11_model_summary.json"

CLUSTER_FEATURES = [
    "history_order_count",
    "history_avg_order_value",
    "history_avg_quantity",
    "history_avg_discount_rate",
]
NUMERIC_FEATURES = [
    "Days for shipment (scheduled)",
    "order_month",
    "order_weekday",
    "order_hour",
    "line_items",
    "total_quantity",
    "unique_products",
    "unique_categories",
    "order_value",
    "total_discount",
    "avg_discount_rate",
    "avg_product_price",
    *CLUSTER_FEATURES,
]
CATEGORICAL_FEATURES = [
    "Shipping Mode",
    "Market",
    "Order Region",
    "Customer Segment",
    "customer_cluster",
]


def save_csv(frame, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(frame.columns)
        writer.writerows(row for row in frame.toLocalIterator())
    print(f"CSV output: {destination}")


def write_records(records, destination: Path, fieldnames) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def save_prediction_csv(model_frames, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {destination}")
    columns = [
        "model",
        "order_id",
        "label",
        "prediction",
        "late_probability",
        "Shipping Mode",
        "Market",
        "Order Region",
        "order_month",
        "customer_cluster",
    ]
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        for model_name, frame in model_frames:
            for row in frame.toLocalIterator():
                writer.writerow(
                    [
                        model_name,
                        row["order_id"],
                        row["label"],
                        row["prediction"],
                        float(row["probability"][1]),
                        row["Shipping Mode"],
                        row["Market"],
                        row["Order Region"],
                        row["order_month"],
                        row["customer_cluster"],
                    ]
                )
    print(f"CSV output: {destination}")


def order_level_table(data):
    return (
        data.groupBy("Order Id")
        .agg(
            F.min("Late_delivery_risk").cast("double").alias("label"),
            F.min("Customer Id").alias("customer_id"),
            F.min("Shipping Mode").alias("Shipping Mode"),
            F.min("Market").alias("Market"),
            F.min("Order Region").alias("Order Region"),
            F.min("Customer Segment").alias("Customer Segment"),
            F.min("Days for shipment (scheduled)").alias(
                "Days for shipment (scheduled)"
            ),
            F.min("order_month").alias("order_month"),
            F.min("order_weekday").alias("order_weekday"),
            F.min("order_hour").alias("order_hour"),
            F.countDistinct("Order Item Id").alias("line_items"),
            F.sum("Order Item Quantity").alias("total_quantity"),
            F.countDistinct("Product Card Id").alias("unique_products"),
            F.countDistinct("Category Id").alias("unique_categories"),
            F.sum("Order Item Total").alias("order_value"),
            F.sum("Order Item Discount").alias("total_discount"),
            F.avg("Order Item Discount Rate").alias("avg_discount_rate"),
            F.avg("Order Item Product Price").alias("avg_product_price"),
            F.min("order date (DateOrders)").alias("order_date"),
        )
        .withColumn(
            "order_timestamp",
            F.coalesce(
                F.to_timestamp("order_date", "M/d/yyyy H:mm"),
                F.to_timestamp("order_date", "M/d/yyyy H:mm:ss"),
            ),
        )
        .withColumnRenamed("Order Id", "order_id")
    )


def make_pipeline(classifier, model_name):
    indexers = [
        StringIndexer(
            inputCol=column,
            outputCol=f"{model_name}_{i}_index",
            handleInvalid="keep",
        )
        for i, column in enumerate(CATEGORICAL_FEATURES)
    ]
    index_columns = [stage.getOutputCol() for stage in indexers]
    encoded_columns = [f"{model_name}_{i}_ohe" for i in range(len(index_columns))]
    encoder = OneHotEncoder(
        inputCols=index_columns,
        outputCols=encoded_columns,
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=encoded_columns + NUMERIC_FEATURES,
        outputCol="features",
        handleInvalid="keep",
    )
    return Pipeline(stages=indexers + [encoder, assembler, classifier])


def tune_and_evaluate(train, test, model_name, classifier, parameter_grid):
    pipeline = make_pipeline(classifier, model_name)
    evaluator = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    cross_validator = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=parameter_grid,
        evaluator=evaluator,
        numFolds=3,
        seed=42,
        parallelism=2,
    )
    fitted = cross_validator.fit(train)
    predictions = fitted.bestModel.transform(test).cache()

    metric_values = {}
    for metric in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]:
        metric_values[metric] = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=metric
        ).evaluate(predictions)
    metric_values["roc_auc"] = evaluator.evaluate(predictions)

    classifier_model = fitted.bestModel.stages[-1]
    if model_name == "LogisticRegression":
        metric_values["best_reg_param"] = float(classifier_model.getRegParam())
        metric_values["best_elastic_net_param"] = float(
            classifier_model.getElasticNetParam()
        )
    else:
        metric_values["best_num_trees"] = int(classifier_model.getNumTrees)
        metric_values["best_max_depth"] = int(classifier_model.getMaxDepth())

    confusion = predictions.groupBy("label", "prediction").count().orderBy(
        "label", "prediction"
    )
    output_predictions = predictions.select(
        "order_id",
        "label",
        "prediction",
        "probability",
        "Shipping Mode",
        "Market",
        "Order Region",
        "order_month",
        "customer_cluster",
    )

    feature_attributes = predictions.schema["features"].metadata.get(
        "ml_attr", {}
    ).get("attrs", {})
    feature_names = {
        int(attribute["idx"]): attribute.get("name", f"feature_{attribute['idx']}")
        for attributes in feature_attributes.values()
        for attribute in attributes
    }
    if model_name == "LogisticRegression":
        coefficients = classifier_model.coefficients.toArray().tolist()
        importance_rows = [
            {"feature": feature_names.get(i, f"feature_{i}"), "coefficient": value}
            for i, value in enumerate(coefficients)
        ]
        importance_kind = "coefficient"
    else:
        importances = classifier_model.featureImportances.toArray().tolist()
        importance_rows = [
            {"feature": feature_names.get(i, f"feature_{i}"), "importance": value}
            for i, value in enumerate(importances)
        ]
        importance_rows.sort(key=lambda item: item["importance"], reverse=True)
        importance_kind = "importance"

    return fitted, predictions, metric_values, confusion, output_predictions, importance_rows, importance_kind


def main() -> None:
    if not CLEAN.is_file():
        raise FileNotFoundError(f"Clean dataset not found: {CLEAN}")
    MODELS.mkdir(parents=True, exist_ok=True)
    planned_outputs = [
        "13_classifier_metrics.csv",
        "14_model_confusion_matrix.csv",
        "15_logistic_coefficients.csv",
        "16_random_forest_importance.csv",
        "17_test_predictions.csv",
        "11_model_summary.json",
    ]
    if any((TABLES / name).exists() for name in planned_outputs):
        raise FileExistsError("A model output already exists; preserve it before rerunning.")

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("DataCo Customer Clustering and Prediction")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "24")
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
        orders = order_level_table(data)
        total_orders = orders.count()
        invalid_dates = orders.where(F.col("order_timestamp").isNull()).count()
        if invalid_dates:
            raise ValueError(f"Found {invalid_dates} order rows without a valid timestamp.")

        # Use a timestamp cutoff near the 80th percentile; this keeps each order
        # intact and holds out a forward-in-time period without a global row window.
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
        train_count = train_raw.count()
        test_count = test_raw.count()

        if train_count + test_count != total_orders:
            raise ValueError("The chronological holdout does not cover every order once.")

        cluster_assembler = VectorAssembler(
            inputCols=CLUSTER_FEATURES,
            outputCol="cluster_unscaled",
            handleInvalid="error",
        )
        train_cluster_vectors = cluster_assembler.transform(train_raw)
        scaler = StandardScaler(
            inputCol="cluster_unscaled",
            outputCol="cluster_features",
            withMean=True,
            withStd=True,
        ).fit(train_cluster_vectors)
        train_scaled = scaler.transform(train_cluster_vectors)
        test_scaled = scaler.transform(cluster_assembler.transform(test_raw))

        cluster_evaluator = ClusteringEvaluator(
            featuresCol="cluster_features", predictionCol="prediction", metricName="silhouette"
        )
        silhouette_rows = []
        candidate_models = []
        for k in range(2, 7):
            kmeans = KMeans(
                k=k,
                seed=42,
                maxIter=30,
                featuresCol="cluster_features",
                predictionCol="customer_cluster",
            ).fit(train_scaled)
            scored = kmeans.transform(train_scaled)
            silhouette = float(
                cluster_evaluator.evaluate(
                    scored.withColumnRenamed("customer_cluster", "prediction")
                )
            )
            silhouette_rows.append({"k": k, "silhouette": silhouette})
            candidate_models.append((silhouette, kmeans, k))
            print(f"K-Means k={k}; silhouette={silhouette:.4f}")

        best_silhouette, best_kmeans, best_k = max(
            candidate_models, key=lambda candidate: candidate[0]
        )
        train_segmented = best_kmeans.transform(train_scaled)
        test_segmented = best_kmeans.transform(test_scaled)
        train_join = train_segmented.select("order_id", "customer_cluster")
        test_join = test_segmented.select("order_id", "customer_cluster")

        train_model = (
            train_raw.join(train_join, "order_id")
            .withColumn("customer_cluster", F.col("customer_cluster").cast("string"))
            .select(
                "order_id",
                "label",
                *CATEGORICAL_FEATURES,
                *NUMERIC_FEATURES,
            )
            .repartition(8)
            .localCheckpoint(eager=True)
        )
        test_model = (
            test_raw.join(test_join, "order_id")
            .withColumn("customer_cluster", F.col("customer_cluster").cast("string"))
            .select(
                "order_id",
                "label",
                *CATEGORICAL_FEATURES,
                *NUMERIC_FEATURES,
            )
            .repartition(8)
            .localCheckpoint(eager=True)
        )

        # The order-level target is checked by the earlier EDA; this additionally
        # records class balance in the forward-in-time holdout.
        split_class_counts = {
            "train": {
                str(row["label"]): int(row["count"])
                for row in train_model.groupBy("label").count().collect()
            },
            "test": {
                str(row["label"]): int(row["count"])
                for row in test_model.groupBy("label").count().collect()
            },
        }

        silhouette_rows.sort(key=lambda row: row["k"])
        silhouette_path = TABLES / "11_cluster_silhouette.csv"
        if not silhouette_path.exists():
            write_records(silhouette_rows, silhouette_path, ["k", "silhouette"])
        cluster_profiles = (
            train_segmented.groupBy("customer_cluster")
            .agg(
                F.count("*").alias("training_orders"),
                F.round(F.avg("history_order_count"), 2).alias("avg_prior_orders"),
                F.round(F.avg("history_avg_order_value"), 2).alias(
                    "avg_historical_order_value"
                ),
                F.round(F.avg("history_avg_quantity"), 2).alias(
                    "avg_historical_quantity"
                ),
                F.round(F.avg("history_avg_discount_rate"), 4).alias(
                    "avg_historical_discount_rate"
                ),
            )
            .orderBy("customer_cluster")
        )
        cluster_profile_path = TABLES / "12_customer_cluster_profiles.csv"
        if not cluster_profile_path.exists():
            save_csv(cluster_profiles, cluster_profile_path)

        lr = LogisticRegression(
            labelCol="label",
            featuresCol="features",
            maxIter=60,
            standardization=True,
        )
        lr_grid = (
            ParamGridBuilder()
            .addGrid(lr.regParam, [0.01, 0.1])
            .addGrid(lr.elasticNetParam, [0.0])
            .build()
        )
        rf = RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            seed=42,
        )
        rf_grid = (
            ParamGridBuilder()
            .addGrid(rf.maxDepth, [8, 14])
            .addGrid(rf.numTrees, [50])
            .build()
        )

        lr_fit, lr_pred, lr_metrics, lr_confusion, lr_output, lr_importance, _ = tune_and_evaluate(
            train_model, test_model, "LogisticRegression", lr, lr_grid
        )
        rf_fit, rf_pred, rf_metrics, rf_confusion, rf_output, rf_importance, _ = tune_and_evaluate(
            train_model, test_model, "RandomForest", rf, rf_grid
        )

        write_records(
            lr_importance,
            TABLES / "15_logistic_coefficients.csv",
            ["feature", "coefficient"],
        )
        write_records(
            rf_importance,
            TABLES / "16_random_forest_importance.csv",
            ["feature", "importance"],
        )

        metric_rows = []
        for model_name, metrics in [
            ("Logistic Regression", lr_metrics),
            ("Random Forest", rf_metrics),
        ]:
            metric_rows.append({"model": model_name, **metrics})
        write_records(
            metric_rows,
            TABLES / "13_classifier_metrics.csv",
            list(dict.fromkeys(key for row in metric_rows for key in row.keys())),
        )

        confusion_all = (
            lr_confusion.withColumn("model", F.lit("Logistic Regression"))
            .unionByName(
                rf_confusion.withColumn("model", F.lit("Random Forest"))
            )
            .select("model", "label", "prediction", "count")
            .orderBy("model", "label", "prediction")
        )
        save_csv(confusion_all, TABLES / "14_model_confusion_matrix.csv")

        save_prediction_csv(
            [
                ("Logistic Regression", lr_output),
                ("Random Forest", rf_output),
            ],
            TABLES / "17_test_predictions.csv",
        )

        summary = {
            "input_rows": int(data.count()),
            "distinct_orders": int(total_orders),
            "train_orders": int(train_count),
            "test_orders": int(test_count),
            "split_method": "chronological timestamp cutoff near 80/20; whole orders kept together",
            "split_reason": "holds out the latest orders to reflect future prediction",
            "training_cutoff_timestamp": str(cutoff_timestamp),
            "split_target_counts": split_class_counts,
            "cluster_method": "K-Means on prior-order features; fit on training period only",
            "cluster_features": CLUSTER_FEATURES,
            "selected_k": int(best_k),
            "selected_k_silhouette": float(best_silhouette),
            "model_tuning": "3-fold cross-validation within the training period",
            "model_metrics": {
                "Logistic Regression": lr_metrics,
                "Random Forest": rf_metrics,
            },
        }
        MODEL_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Distinct orders: {total_orders:,}")
        print(f"Chronological split: train={train_count:,}; test={test_count:,}")
        print(f"Selected customer segment count: k={best_k}; silhouette={best_silhouette:.4f}")
        print(json.dumps(summary["model_metrics"], indent=2))
        print(f"Model summary: {MODEL_SUMMARY}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
