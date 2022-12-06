from pyspark.ml import Pipeline, Transformer
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier, LogisticRegression, \
    LinearSVC, NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler, Imputer, StringIndexer, PolynomialExpansion
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.sql import SparkSession, DataFrame
import numpy as np
import sys


def getSparkSession():
    spark = SparkSession \
        .builder \
        .master("local[1]") \
        .appName("Mushrooms") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_data(spark, filename):
    """
    функция для чтения данных
    """
    data = spark.read \
        .option("delimiter", ",") \
        .option("inferSchema", "true") \
        .option("header", "true") \
        .csv(filename)
    return data


class DataIndexer(Transformer):
    """
    класс для кодирования всех категориальных колонок
    """
    def __init__(self, columns: list[str]):
        super().__init__()
        self.columns = columns

    def _transform(self, data: DataFrame) -> DataFrame:
        for col in self.columns:
            # для каждой категориальной колонки создаем Indexer
            colIndexer = StringIndexer(inputCol=col,
                                       outputCol=f'{col}_indexed',
                                       handleInvalid="keep")
            # кодируем колонку
            data = colIndexer.fit(data).transform(data)

        result = data.drop(*self.columns)
        return result


def train_model(trainer, param_grid):
    """
    функция для обучения одной модели с подбором гиперпараметров на кросс-валидации
    """
    evaluator = MulticlassClassificationEvaluator(labelCol="class_indexed", predictionCol="prediction",
                                                  metricName="accuracy")

    # определяем общий пайплайн
    pipeline = Pipeline(stages=[indexer,
                                class_indexer,
                                imputer,
                                assembler,
                                polyExpansion,
                                trainer])

    # определяем кросс-валидацию
    cv = CrossValidator(estimator=pipeline,
                        estimatorParamMaps=param_grid,
                        evaluator=evaluator,
                        numFolds=3)

    # фиттим модели
    cvModel = cv.fit(train_data)

    print(f"CV: avg train accuracies: {cvModel.avgMetrics}")
    rawPredictions = cvModel.transform(test_data)
    accuracy = evaluator.evaluate(rawPredictions)
    print(f'Test accuracy: {accuracy}')
    return cvModel


if __name__ == "__main__":

    spark = getSparkSession()

    # читаем данные и делим их на трейн и тест, кэшируем результат
    data = read_data(spark, 'data/mushrooms.csv')
    train_data, test_data = data.randomSplit([0.8, 0.2], seed=10)
    train_data.cache()
    test_data.cache()

    # все шаги пайплана по препроцессингу данных
    # определяем категориальные колонки, которые надо закодировать и создаем indexer
    cat_columns = ["cap-shape", "cap-surface", "cap-color", "bruises", "odor", "gill-attachment", "gill-spacing",
                   "gill-size", "gill-color", "stalk-shape", "stalk-root", "stalk-surface-above-ring",
                   "stalk-surface-below-ring", "stalk-color-above-ring", "stalk-color-below-ring", "veil-type",
                   "veil-color", "ring-number", "ring-type", "spore-print-color", "population", "habitat"]
    indexer = DataIndexer(cat_columns[1:])

    class_indexer = StringIndexer(inputCol="class", outputCol="class_indexed")

    # определяем закодированные категориальные колонки-признаки, в которых надо разобраться с NA и создаем imputer
    imputer = Imputer(strategy="mean", inputCols=[f'{x}_indexed' for x in cat_columns[1:]],
                      outputCols=[f'{x}_imputed' for x in cat_columns[1:]])

    # создаем VectorAssemler для финальной подготовки колонок-признаков
    assembler = VectorAssembler(
        inputCols=[f'{x}_imputed' for x in cat_columns[1:]],
        outputCol="features")

    # так же попробуем полиномиально расширить пространство признаков
    polyExpansion = PolynomialExpansion(degree=2, inputCol="features", outputCol="polyFeatures")

    # далее, для каждой модели определяем trainer и param_grid и отправляем в функцию для кросс-валидации
    # выводим на печать результаты кросс-валидации и результаты на тесте
    # так же печатаем лучшую модель с подобранными гиперпараметрами

    # Decision Tree
    trainer = DecisionTreeClassifier(labelCol="class_indexed", featuresCol="polyFeatures")
    param_grid = ParamGridBuilder() \
        .addGrid(polyExpansion.degree, [1, 2, 3])\
        .addGrid(trainer.maxDepth, [1, 3, 5, 10])\
        .build()
    print()
    print("--------------------------------------")
    print('Decision Tree')
    cvModel = train_model(trainer, param_grid)
    print(cvModel.getEstimatorParamMaps()[np.argmax(cvModel.avgMetrics)])
    sys.stdout.flush()

    # Random Forest
    trainer = RandomForestClassifier(labelCol="class_indexed", featuresCol="polyFeatures")
    param_grid = ParamGridBuilder() \
        .addGrid(polyExpansion.degree, [1, 2, 3])\
        .addGrid(trainer.maxDepth, [1, 3, 5, 10]) \
        .addGrid(trainer.numTrees, [50, 100, 250, 1000]) \
        .build()
    print()
    print("--------------------------------------")
    print('Random Forest')
    cvModel = train_model(trainer, param_grid)
    print(cvModel.getEstimatorParamMaps()[np.argmax(cvModel.avgMetrics)])
    sys.stdout.flush()

    # Logistic Regression
    trainer = LogisticRegression(labelCol="class_indexed", featuresCol="polyFeatures")
    param_grid = ParamGridBuilder() \
        .addGrid(polyExpansion.degree, [1, 2, 3])\
        .addGrid(trainer.elasticNetParam, [0, 0.5, 1]) \
        .addGrid(trainer.regParam, [0.001, 0.01, 0.1, 1, 10]) \
        .build()
    print()
    print("--------------------------------------")
    print('Logistic Regression')
    cvModel = train_model(trainer, param_grid)
    print(cvModel.getEstimatorParamMaps()[np.argmax(cvModel.avgMetrics)])
    sys.stdout.flush()

    # SVM
    trainer = LinearSVC(labelCol="class_indexed", featuresCol="polyFeatures")
    param_grid = ParamGridBuilder() \
        .addGrid(polyExpansion.degree, [1, 2, 3])\
        .addGrid(trainer.regParam, [0.001, 0.01, 0.1, 1, 10]) \
        .build()
    print()
    print("--------------------------------------")
    print('Linear SVM')
    cvModel = train_model(trainer, param_grid)
    print(cvModel.getEstimatorParamMaps()[np.argmax(cvModel.avgMetrics)])
    sys.stdout.flush()

    # Naive Bayes
    trainer = NaiveBayes(labelCol="class_indexed", featuresCol="polyFeatures")
    param_grid = ParamGridBuilder() \
        .addGrid(polyExpansion.degree, [1, 2, 3])\
        .build()
    print()
    print("--------------------------------------")
    print('Naive Bayes')
    cvModel = train_model(trainer, param_grid)
    print(cvModel.getEstimatorParamMaps()[np.argmax(cvModel.avgMetrics)])
    sys.stdout.flush()

    spark.stop()
