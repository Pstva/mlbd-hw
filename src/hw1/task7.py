from pyspark.sql import SparkSession
from pyspark.sql.types import BooleanType


def isCanadaNeighbourFunction(stateName):
    # There are 13 states that border Canada: Maine, New Hampshire, Vermont, New York, Pennsylvania,
    # Ohio, Michigan, Minnesota, North Dakota, Montana, Idaho, Washington and Alaska.
    if stateName in {"ME", "NH", "VT", "NY", "PA", "OH", "MI", "MN", "ND", "MT", "ID", "WA", "AK"}:
        return True
    return False


if __name__ == "__main__":

    spark = SparkSession \
        .builder \
        .master("local[1]") \
        .appName("task 7") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    stateNames = spark.read \
        .option("header", "true") \
        .csv("data/StateNames.csv")

    stateNames.createOrReplaceTempView("stateNames")

    # Используйте датасет StateNames.csv и постройте на его основе список имен девочек (без дублей) по всем штатам,
    # которые граничат с Канадой, рожденных  в период Первой Мировой Войны.

    # Граничит штат ли штат с Канадой, необходимо проверять через UDF - функцию isCanadaNeighbour(stateName),
    # которая возвращает true, если граничит и false, в ином случае.
    # udf
    spark.udf.register("isCanadaNeighbour", isCanadaNeighbourFunction, BooleanType())

    result = spark.sql("SELECT DISTINCT Name "
                       "FROM stateNames "
                       "WHERE Gender=='F' AND Year BETWEEN 1914 AND 1918 AND isCanadaNeighbour(State) IS TRUE "
                       "ORDER BY Name")
    result.show(10)

    # Результат должен быть сохранен в Parquet.
    result.write.parquet('files/hw1.7')

    spark.stop()
