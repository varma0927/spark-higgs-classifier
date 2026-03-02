import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, DoubleType
from pyspark import StorageLevel


RAW_PATH = "data/raw/HIGGS.csv.gz"
PARQUET_OUT = "data/parquet/higgs"


def build_schema() -> StructType:
    
    fields = [StructField("label", DoubleType(), nullable=False)]
    for i in range(1, 29):
        fields.append(StructField(f"f{i}", DoubleType(), nullable=True))
    return StructType(fields)


def main() -> None:
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Missing file: {RAW_PATH}")

    spark = (
        SparkSession.builder
        .appName("HIGGS-Ingest-To-Parquet")
      
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.driver.memory", "6g")
        .getOrCreate()
    )

    t0 = time.time()
    schema = build_schema()

    df = (
        spark.read
        .option("header", "false")
        .schema(schema)
        .csv(RAW_PATH)
    )

   
    print("Schema:")
    df.printSchema()

    row_count = df.count()
    print(f"Rows loaded: {row_count:,}")
    print(f"Columns: {len(df.columns)}")


    print("Label distribution:")
    df.groupBy("label").count().orderBy("label").show()

  
    df = df.repartition(200).persist(StorageLevel.MEMORY_AND_DISK)
    _ = df.count() 
    print("Cached dataset with MEMORY_AND_DISK")

    
    (
        df.write
        .mode("overwrite")
        .parquet(PARQUET_OUT)
    )

    df.unpersist()
    t1 = time.time()
    print(f"Wrote Parquet to: {PARQUET_OUT}")
    print(f"Ingest total time (sec): {t1 - t0:.2f}")

    spark.stop()


if __name__ == "__main__":
    main()
