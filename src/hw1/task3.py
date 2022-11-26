from pyspark.sql import SparkSession


if __name__ == "__main__":
    # создаем сессию spark
    spark = SparkSession \
            .builder \
            .master("local[1]")\
            .appName("task3")\
            .getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")
    sc = spark.sparkContext

    # создаем RDD
    jvmLanguages = sc.parallelize(["Scala", "Java", "Groovy", "Kotlin", "Ceylon"])
    functionalLanguages = sc.parallelize(["Scala", "Kotlin", "JavaScript", "Haskell", "Python"])
    webLanguages = sc.parallelize(["PHP", "Ruby", "Perl", "JavaScript", "Python"])
    mlLanguages = sc.parallelize(["JavaScript", "Python", "Scala"])

    # Найдите все ЯП, запускаемые на JVM и имеющие поддержку ML
    print(jvmLanguages.intersection(mlLanguages).collect())

    # Найдите все ЯП, подходящие для web development, но не являющиеся функциональными
    print(webLanguages.subtract(functionalLanguages).collect())

    # Выведите объединенный список ЯП, запускаемых на JVM и являющихся функциональными, убрав оттуда все дубликаты
    print(jvmLanguages.union(functionalLanguages).distinct().collect())

    spark.stop()
