import os
import time
from pyspark.sql import SparkSession, functions as F

PARQUET_IN = "data/parquet/higgs"
OUT_DIR = "data/tableau"


STATS_SAMPLE_FRACTION = 0.20   
SAMPLE_ROWS_FOR_TABLEAU = 200_000


def main() -> None:
    if not os.path.exists(PARQUET_IN):
        raise FileNotFoundError(f"Missing Parquet folder: {PARQUET_IN}")

    os.makedirs(OUT_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("HIGGS-EDA-Tableau-Export")
        
        .master("local[4]")  
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    t0 = time.time()
    df = spark.read.parquet(PARQUET_IN)

 
    class_dist = df.groupBy("label").count().orderBy("label")
    class_dist.coalesce(1).write.mode("overwrite").option("header", True).csv(
        f"{OUT_DIR}/class_distribution_csv"
    )

    
    null_aggs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
    nulls_wide = df.agg(*null_aggs)

   
    long_rows = []
    for c in df.columns:
        long_rows.append(
            nulls_wide.select(
                F.lit(c).alias("column"),
                F.col(c).cast("long").alias("null_count")
            )
        )
    nulls_long = long_rows[0]
    for r in long_rows[1:]:
        nulls_long = nulls_long.unionByName(r)

    nulls_long.orderBy(F.desc("null_count")).coalesce(1).write.mode("overwrite").option("header", True).csv(
        f"{OUT_DIR}/null_counts_csv"
    )

  
    stats_df = df.sample(withReplacement=False, fraction=STATS_SAMPLE_FRACTION, seed=42)
    feature_cols = [c for c in df.columns if c != "label"]

    agg_exprs = []
    for c in feature_cols:
        agg_exprs.extend([
            F.mean(c).alias(f"{c}_mean"),
            F.stddev(c).alias(f"{c}_std"),
            F.min(c).alias(f"{c}_min"),
            F.max(c).alias(f"{c}_max"),
        ])

    summary_wide = stats_df.agg(*agg_exprs)

    long_rows = []
    for c in feature_cols:
        long_rows.append(
            summary_wide.select(
                F.lit(c).alias("feature"),
                F.col(f"{c}_mean").alias("mean"),
                F.col(f"{c}_std").alias("stddev"),
                F.col(f"{c}_min").alias("min"),
                F.col(f"{c}_max").alias("max"),
            )
        )

    summary_long = long_rows[0]
    for r in long_rows[1:]:
        summary_long = summary_long.unionByName(r)

    summary_long.coalesce(1).write.mode("overwrite").option("header", True).csv(
        f"{OUT_DIR}/feature_summary_csv"
    )

   
    sample_df = df.orderBy(F.rand(seed=42)).limit(SAMPLE_ROWS_FOR_TABLEAU)
    sample_df.coalesce(1).write.mode("overwrite").option("header", True).csv(
        f"{OUT_DIR}/higgs_sample_csv"
    )

    t1 = time.time()
    print(" Wrote Tableau exports into data/tableau/")
    print("Folders:")
    print(f" - {OUT_DIR}/class_distribution_csv")
    print(f" - {OUT_DIR}/null_counts_csv")
    print(f" - {OUT_DIR}/feature_summary_csv  (computed on {int(STATS_SAMPLE_FRACTION*100)}% sample)")
    print(f" - {OUT_DIR}/higgs_sample_csv     ({SAMPLE_ROWS_FOR_TABLEAU:,} rows)")
    print(f"Total EDA export time (sec): {t1 - t0:.2f}")

    spark.stop()


if __name__ == "__main__":
    main()