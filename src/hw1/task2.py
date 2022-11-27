from pyspark.sql import SparkSession
from math import log


if __name__ == "__main__":
    # создаем сессию spark
    spark = SparkSession \
            .builder \
            .master("local[1]")\
            .appName("task2")\
            .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    sc = spark.sparkContext

    # Создайте RDD с числами от 1 до 100 000 из 10 партиций
    numbers_rdd = sc.parallelize(range(1, 100000), 10)

    # Сохраните коллекцию в текстовый файл
    numbers_rdd.saveAsTextFile('files/hw1.2')

    # Загрузите RDD из файла и посчитайте экспоненту от каждого числа
    numbers_rdd = sc.textFile('files/hw1.2').map(lambda x: int(x)).cache()

    # Превратите эту RDD в RDD пар, где ключ - это остаток от деления исходного числа на 100,
    # а значение - значение экспоненты
    # numbers_rdd = numbers_rdd.map(lambda x: (x % 100, exp(x % 100)))
    numbers_rdd = numbers_rdd.map(lambda x: (x % 100, log(x)))

    # Сгруппируйте по ключу полученную RDD и посчитайте для каждого ключа количество элементов - значений,
    # у которых 1 цифра после запятой - это четное число.
    numbers_rdd = numbers_rdd.groupByKey().mapValues(lambda xs: len([x for x in xs if int(10 * x) % 2 == 0]))

    # Распечатайте результат группировки в стандартный поток вывода (на экран)
    result = numbers_rdd.collect()

    # просто для удобства скрина потом всего это вывода
    for i in range(len(result)):
        if ((i + 1) % 10) == 0:
            print()
        else:
            print(result[i], end=' ', sep='')

    spark.stop()
