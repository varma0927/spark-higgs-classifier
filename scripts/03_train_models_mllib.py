import os
import time
import json
import csv
from typing import Dict, List, Tuple

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
from pyspark import StorageLevel

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression,
    LinearSVC,
    RandomForestClassifier,
    GBTClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.functions import vector_to_array


PARQUET_IN = "data/parquet/higgs"
OUT_DIR = "data/tableau"


TRAIN_FRACTION = 0.30
SEED = 42

ROC_SAMPLE_ROWS = 200_000


def ensure_outdir() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)


def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("HIGGS-MLlib-Training")
        .master("local[4]")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def split_data(df):
    train, test = df.randomSplit([0.8, 0.2], seed=SEED)
    return train, test


def compute_metrics(pred_df) -> Dict[str, float]:
    evaluator_auc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    evaluator_acc = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    evaluator_f1 = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )
    return {
        "auc": float(evaluator_auc.evaluate(pred_df)),
        "accuracy": float(evaluator_acc.evaluate(pred_df)),
        "f1": float(evaluator_f1.evaluate(pred_df)),
    }


def confusion_matrix_long(pred_df):
    return (
        pred_df.groupBy(
            F.col("label").cast("int").alias("actual"),
            F.col("prediction").cast("int").alias("predicted"),
        )
        .count()
        .orderBy("actual", "predicted")
    )


def export_single_csv_folder(df, out_path_folder: str) -> None:
   
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(out_path_folder)


def write_small_csv(path: str, header: List[str], rows: List[Tuple]) -> None:
   
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def _score_column(pred_df):
    """
    Build a numeric score column for ROC:
    - If probability exists (LR/RF/GBT): score = probability[1]
    - Else (LinearSVC): rawPrediction is VectorUDT => score = rawPrediction[1]
    """
    if "probability" in pred_df.columns:
        return vector_to_array(F.col("probability")).getItem(1).alias("score")
    return vector_to_array(F.col("rawPrediction")).getItem(1).alias("score")


def export_roc_points(pred_df, out_folder: str) -> None:
    """
    Export approx ROC points for Tableau (computed on a sample to keep it fast).
    """
    pred_small = pred_df.orderBy(F.rand(seed=SEED)).limit(ROC_SAMPLE_ROWS)
    scored = pred_small.select("label", _score_column(pred_small))

    w_rank = Window.orderBy(F.desc("score"))
    binned = scored.withColumn("bin", F.ntile(200).over(w_rank))

    agg = (
        binned.groupBy("bin")
        .agg(
            F.max("score").alias("threshold"),
            F.sum(F.when(F.col("label") == 1.0, 1).otherwise(0)).alias("tp_bin"),
            F.sum(F.when(F.col("label") == 0.0, 1).otherwise(0)).alias("fp_bin"),
        )
        .orderBy(F.desc("threshold"))
    )

    totals = scored.agg(
        F.sum(F.when(F.col("label") == 1.0, 1).otherwise(0)).alias("P"),
        F.sum(F.when(F.col("label") == 0.0, 1).otherwise(0)).alias("N"),
    ).collect()[0]
    P = float(totals["P"])
    N = float(totals["N"])

    w_cum = Window.orderBy(F.desc("threshold")).rowsBetween(Window.unboundedPreceding, 0)
    roc = (
        agg.withColumn("TP", F.sum("tp_bin").over(w_cum))
        .withColumn("FP", F.sum("fp_bin").over(w_cum))
        .withColumn("TPR", F.col("TP") / F.lit(P))
        .withColumn("FPR", F.col("FP") / F.lit(N))
        .select("threshold", "TPR", "FPR")
        .orderBy("FPR")
    )

    export_single_csv_folder(roc, out_folder)


def feature_importance_rows(model, feature_names: List[str], model_name: str):
    rows = []
    if hasattr(model, "featureImportances"):
        imp = model.featureImportances.toArray().tolist()
        for f, v in zip(feature_names, imp):
            rows.append((model_name, f, float(v)))
    elif hasattr(model, "coefficients"):
        coef = model.coefficients.toArray().tolist()
        for f, v in zip(feature_names, coef):
            rows.append((model_name, f, float(abs(v))))
    return rows


def main() -> None:
    ensure_outdir()
    spark = build_spark()

    df = spark.read.parquet(PARQUET_IN)

    if TRAIN_FRACTION < 1.0:
        df = df.sample(withReplacement=False, fraction=TRAIN_FRACTION, seed=SEED)

    feature_cols = [c for c in df.columns if c != "label"]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

    train_df, test_df = split_data(df)

    train_df = train_df.persist(StorageLevel.MEMORY_AND_DISK)
    test_df = test_df.persist(StorageLevel.MEMORY_AND_DISK)
    _ = train_df.count()
    _ = test_df.count()

    models = [
        ("LogReg", LogisticRegression(featuresCol="features", labelCol="label", maxIter=20, regParam=0.01, elasticNetParam=0.0)),
        ("LinearSVC", LinearSVC(featuresCol="features", labelCol="label", maxIter=20, regParam=0.01)),
        ("RandomForest", RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=10)),
        ("GBT", GBTClassifier(featuresCol="features", labelCol="label", maxIter=50, maxDepth=5)),
    ]

    metrics_rows: List[Tuple] = []
    fi_rows: List[Tuple] = []
    cm_all = None

    for name, clf in models:
        print(f"\n=== Training {name} ===")
        t0 = time.time()

        pipe = Pipeline(stages=[assembler, scaler, clf])
        pipeline_model = pipe.fit(train_df)

        train_time = time.time() - t0
        print(f"{name} train_time_sec: {train_time:.2f}")

        pred_full = pipeline_model.transform(test_df)

        base_cols = ["label", "prediction", "rawPrediction"]
        if "probability" in pred_full.columns:
            base_cols.append("probability")

        pred = pred_full.select(*base_cols).persist(StorageLevel.MEMORY_AND_DISK)
        _ = pred.count()

        m = compute_metrics(pred)
        metrics_rows.append((name, m["auc"], m["f1"], m["accuracy"], float(train_time)))

        cm = confusion_matrix_long(pred).withColumn("model", F.lit(name))
        cm_all = cm if cm_all is None else cm_all.unionByName(cm)

        export_roc_points(pred, f"{OUT_DIR}/roc_points_{name}_csv")

        last_stage = pipeline_model.stages[-1]
        fi_rows.extend(feature_importance_rows(last_stage, feature_cols, name))

        pred.unpersist()

   
    write_small_csv(
        f"{OUT_DIR}/model_metrics.csv",
        ["model", "auc", "f1", "accuracy", "train_time_sec"],
        metrics_rows,
    )

    write_small_csv(
        f"{OUT_DIR}/feature_importance.csv",
        ["model", "feature", "importance"],
        fi_rows,
    )

    export_single_csv_folder(
        cm_all.select("model", "actual", "predicted", "count"),
        f"{OUT_DIR}/confusion_matrix_long_csv",
    )

    cfg = {
        "TRAIN_FRACTION": TRAIN_FRACTION,
        "ROC_SAMPLE_ROWS": ROC_SAMPLE_ROWS,
        "SEED": SEED,
        "models": [m[0] for m in models],
        "spark": {
            "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
            "master": "local[4]",
            "driver_memory": spark.conf.get("spark.driver.memory", "unknown"),
        },
    }
    with open(f"{OUT_DIR}/run_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    print("\n Exports written to data/tableau/")
    print(" - model_metrics.csv (single file)")
    print(" - feature_importance.csv (single file)")
    print(" - confusion_matrix_long_csv (open part-*.csv)")
    print(" - roc_points_*_csv folders (open part-*.csv per model)")
    print("Note: ROC computed on a prediction sample for laptop stability.")

    train_df.unpersist()
    test_df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()