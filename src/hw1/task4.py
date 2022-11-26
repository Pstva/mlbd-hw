from pyspark.sql import SparkSession


def calc_avg_name(salaries):
    rdd = sc.parallelize(salaries)
    rdd = rdd.map(lambda x: x.split()).map(lambda x: (x[0], float(x[1])))
    rdd = rdd.groupByKey().mapValues(lambda x: sum(x) / len(x))
    return rdd.collect()


if __name__ == "__main__":
    # создаем сессию spark
    spark = SparkSession \
            .builder \
            .master("local[1]")\
            .appName("task4")\
            .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    sc = spark.sparkContext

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

    res = calc_avg_name(salaries)
    print(res)

    spark.stop()
