from pyspark.sql import SparkSession
from pyspark.mllib.stat import Statistics

if __name__ == "__main__":
    # создаем сессию spark
    spark = SparkSession \
            .builder \
            .master("local[1]")\
            .appName("task5")\
            .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    sc = spark.sparkContext

    rdd = sc.parallelize([-1, 1, 3, 2, 2, 150, 1, 2, 3, 2, 2, 1, 1, 1, -100, 2, 2, 3, 4, 1, 1, 3, 4])
    mean_value = rdd.mean()
    std_value = rdd.stdev()
    rdd2 = rdd.filter(lambda x: abs(x - mean_value) <= std_value).map(float)
    print(f'Данные после фильтрации: ', rdd2.collect())
    kstest = Statistics.kolmogorovSmirnovTest
    ksmodel = kstest(rdd2, "norm")
    p_value = ksmodel.pValue
    if p_value < 0.05:
        print(f'Гипотеза о нормальности отклонена с p-value={p_value} (Колмогоров-Смирнов тест)')
    else:
        print(f'Гипотеза о нормальности не м.б. отклонена, p-value={p_value} (Колмогоров-Смирнов тест)')

    spark.stop()
