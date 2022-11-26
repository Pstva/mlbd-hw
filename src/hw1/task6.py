from pyspark.sql import SparkSession
from pyspark.sql.types import StringType
from pyspark.sql.functions import split


def calc_avg_salary(salaries):
    # Напишите функцию, которая будет принимать на вход данный набор
    # и подсчитывать среднюю зарплату в разрезе сотрудников, но теперь при помощи DataFrames.

    df = spark.createDataFrame(salaries, StringType())
    df = df.withColumn('name', split(df['value'], ' ').getItem(0)) \
        .withColumn('salary', split(df['value'], ' ').getItem(1).cast('float'))
    df2 = df.groupby('name').mean('salary')
    return df2


if __name__ == "__main__":

    spark = SparkSession \
        .builder \
        .master("local[1]") \
        .appName("task6") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")

    # Возьмите данные из задачи про расчет средних зарплат.
    salaries = [
        "John 1900 January",
        "Mary 2000 January",
        "John 1800 February",
        "John 1000 March",
        "Mary 1500 February",
        "Mary 2900 March",
        "Mary 1600 April",
        "John 2800 April"
    ]

    df2 = calc_avg_salary(salaries)
    df2.printSchema()
    df2.show(truncate=False)

    #Результат сохраните в JSON.
    df2.write.json('files/hw1.6')

    spark.stop()