# etl_job.py
# PySpark ETL para NYC Yellow Taxi (local o cluster)
import argparse
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, IntegerType, DoubleType, StringType
)
from pyspark.sql.functions import (
    to_timestamp, col, year, month, dayofmonth, hour,
    floor, expr, approx_count_distinct, count
)

# Ajusta el esquema si tus CSV usan nombres distintos
NYC_SCHEMA = StructType([
    StructField("VendorID", StringType(), True),
    StructField("tpep_pickup_datetime", StringType(), True),
    StructField("tpep_dropoff_datetime", StringType(), True),
    StructField("passenger_count", IntegerType(), True),
    StructField("trip_distance", DoubleType(), True),
    StructField("RatecodeID", StringType(), True),
    StructField("store_and_fwd_flag", StringType(), True),
    StructField("PULocationID", StringType(), True),
    StructField("DOLocationID", StringType(), True),
    StructField("payment_type", StringType(), True),
    StructField("fare_amount", DoubleType(), True),
    StructField("extra", DoubleType(), True),
    StructField("mta_tax", DoubleType(), True),
    StructField("tip_amount", DoubleType(), True),
    StructField("tolls_amount", DoubleType(), True),
    StructField("improvement_surcharge", DoubleType(), True),
    StructField("total_amount", DoubleType(), True),
    StructField("congestion_surcharge", DoubleType(), True)
])

def build_spark(app_name="nyc_taxi_etl"):
    spark = SparkSession.builder \
        .appName(app_name) \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.shuffle.partitions", "200") \
        .getOrCreate()
    return spark

def main(input_path, output_path, metrics_path):
    spark = build_spark()

    # 1) Leer CSV(s) (soporta comodín)
    df_raw = spark.read.option('header', True).schema(NYC_SCHEMA).csv(input_path)

    # 2) Conversiones y cálculos
    df = df_raw.withColumn('pickup_ts', to_timestamp(col('tpep_pickup_datetime'))) \
               .withColumn('dropoff_ts', to_timestamp(col('tpep_dropoff_datetime'))) \
               .withColumn('trip_seconds', (col('dropoff_ts').cast('long') - col('pickup_ts').cast('long')))

    # Rellenar nulos en columnas monetarias
    df = df.fillna({
        'fare_amount': 0.0,
        'tip_amount': 0.0,
        'total_amount': 0.0,
        'trip_distance': 0.0
    })

    # 3) Filtrado de outliers simples
    df = df.filter(
        (col('trip_distance') >= 0) &
        (col('trip_seconds') > 0) &
        (col('total_amount') >= 0) &
        (col('total_amount') < 1000)
    )

    # 4) Enriquecimientos temporales
    df = df.withColumn('year', year(col('pickup_ts'))) \
           .withColumn('month', month(col('pickup_ts'))) \
           .withColumn('day', dayofmonth(col('pickup_ts'))) \
           .withColumn('hour', hour(col('pickup_ts')))

    # 5) Zona (si no tienes lat/lon usar PULocationID)
    df = df.withColumn('pu_zone', col('PULocationID'))

    # 6) Optimización: reparticionamiento y cache si se va a reutilizar
    df = df.repartition('year', 'month')
    df.cache()

    # 7) Escribir transformados en Parquet particionado
    df.write.mode('append').partitionBy('year', 'month').parquet(output_path)

    # 8) Métricas agregadas
    trips_by_hour = df.groupBy('year', 'month', 'day', 'hour').count().withColumnRenamed('count', 'trips')
    trips_by_hour.write.mode('overwrite').partitionBy('year', 'month').parquet(f"{metrics_path}/trips_by_hour")

    trips_by_zone = df.groupBy('year', 'month', 'pu_zone').count().withColumnRenamed('count', 'trips')
    trips_by_zone.write.mode('overwrite').partitionBy('year', 'month').parquet(f"{metrics_path}/trips_by_zone")

    # 9) Resumen estadístico
    summary = df.agg(
        count('*').alias('total_trips'),
        approx_count_distinct('VendorID').alias('vendors'),
        expr('percentile_approx(trip_distance, 0.5)').alias('median_trip_distance'),
        expr('percentile_approx(total_amount, 0.5)').alias('median_total_amount')
    )
    summary.coalesce(1).write.mode('overwrite').json(f"{metrics_path}/summary")

    # 10) Liberar cache y cerrar
    df.unpersist()
    spark.stop()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NYC Taxi ETL PySpark')
    parser.add_argument('--input', required=True, help='Ruta de entrada (comodín) ej: /path/yellow_tripdata_*.csv')
    parser.add_argument('--output', required=True, help='Ruta salida parquet')
    parser.add_argument('--metrics', required=True, help='Ruta salida métricas')
    args = parser.parse_args()
    main(args.input, args.output, args.metrics)
