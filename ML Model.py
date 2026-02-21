# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml import Pipeline
import matplotlib.pyplot as plt
import pandas as pd

# Table name
ML_READY_TABLE = "workspace.gold.ml_ready"

print(f"📊 Reading from: {ML_READY_TABLE}")

# COMMAND ----------

# 1. Load and Explore Data


# Load ML-ready data
df = spark.table(ML_READY_TABLE)

print(f"Total matches: {df.count()}")
print(f"Total columns: {len(df.columns)}")

# Check target distribution
print("\n📊 Target Distribution:")
df.groupBy("is_high_scoring").count().show()

df.select("total_goals").describe().show()

# Check date range
print("\n📅 Date Range:")
df.select(
    F.min("match_date").alias("earliest"),
    F.max("match_date").alias("latest")
).show()

# COMMAND ----------

# 2. Define Features


# Define feature columns (exclude identifiers and targets)
feature_columns = [
    # Home team form
    "home_avg_goals_last5",
    "home_avg_shots_on_target_last5",
    "home_avg_saves_forced_last5",
    "home_win_rate_last5",

    # Home team season
    "home_goals_last",
    "home_shots_on_target_last",
    "home_corners_last",
    "home_saves_forced_last",

    # Home team season
    "home_season_avg_goals",
    "home_season_avg_shots_on_target",
    
    # Away team form
    "away_avg_goals_last5",
    "away_avg_shots_on_target_last5",
    "away_avg_saves_forced_last5",
    "away_win_rate_last5",

    "away_goals_last",
    "away_shots_on_target_last",
    "away_saves_forced_last",
    
    # Away team season
    "away_season_avg_goals",
    "away_season_avg_shots_on_target",
    
    # Head-to-head
    "h2h_avg_total_goals",
    "h2h_avg_total_shots",
    
    # Combined
    "combined_avg_goals_last5",
    "combined_goals_last",
    "combined_avg_shots_on_target_last5",
    "combined_shots_on_target_last",
    "combined_season_avg_goals"

]

print(f"✅ Using {len(feature_columns)} features")
print("\nFeature list:")
for feat in feature_columns:
    print(f"  - {feat}")

# COMMAND ----------

# 3. Handle Missing Values
# 
# Fill nulls with 0 (conservative approach - indicates no history)

# Fill missing values with 0
df_clean = df.fillna(0, subset=feature_columns)

print("✅ Filled missing values with 0")

# Verify no nulls remain in features
null_counts = df_clean.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c) 
    for c in feature_columns
]).collect()[0].asDict()

nulls_remaining = sum(null_counts.values())
print(f"Nulls remaining in features: {nulls_remaining}")

# COMMAND ----------

# COMMAND ----------

# 4. Time-Based Train/Test Split

# Determine split date (e.g., use 80% for training)
total_matches = df_clean.count()
split_ratio = 0.8

# Get dates sorted
dates_df = df_clean.select("match_date").distinct().orderBy("match_date")
dates_list = [row.match_date for row in dates_df.collect()]

split_index = int(len(dates_list) * split_ratio)
split_date = dates_list[split_index]

print(f"📅 Split Strategy:")
print(f"   Total matches: {total_matches}")
print(f"   Split date: {split_date}")
print(f"   Train: matches before {split_date}")
print(f"   Test: matches on/after {split_date}")

# Split data
df_train = df_clean.filter(F.col("match_date") < split_date)
df_test = df_clean.filter(F.col("match_date") >= split_date)

train_count = df_train.count()
test_count = df_test.count()

print(f"\n✅ Split complete:")
print(f"   Training set: {train_count} matches ({train_count/total_matches*100:.1f}%)")
print(f"   Test set: {test_count} matches ({test_count/total_matches*100:.1f}%)")

# Check target distribution in each set
print("\n📊 Training set target distribution:")
df_train.groupBy("is_high_scoring").count().show()

print("📊 Test set target distribution:")
df_test.groupBy("is_high_scoring").count().show()


# COMMAND ----------

pdf = df_train.select(feature_columns + ["total_goals"]).toPandas()

corr_matrix = pdf.corr()

corr_matrix



# COMMAND ----------

# 6. Model 2: Regression (Interest Score)
# Random Forest Regressor


# Prepare features for regression
assembler_reg = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features",
    handleInvalid="keep"
)

# Random Forest Regressor
rf_regressor = RandomForestRegressor(
    labelCol="total_goals",
    featuresCol="features",
    numTrees=100,
    maxDepth=10,
    seed=42
)

# Create pipeline
pipeline_reg = Pipeline(stages=[assembler_reg, rf_regressor])

# Train model
print("🚀 Training Random Forest Regressor...")
model_reg = pipeline_reg.fit(df_train)
print("✅ Training complete!")

# COMMAND ----------

# COMMAND ----------

# Make predictions
predictions_reg = model_reg.transform(df_test)

# Evaluate regression model
evaluator_rmse = RegressionEvaluator(
    labelCol="total_goals",
    predictionCol="prediction",
    metricName="rmse"
)

evaluator_mae = RegressionEvaluator(
    labelCol="total_goals",
    predictionCol="prediction",
    metricName="mae"
)

evaluator_r2 = RegressionEvaluator(
    labelCol="total_goals",
    predictionCol="prediction",
    metricName="r2"
)

rmse = evaluator_rmse.evaluate(predictions_reg)
mae = evaluator_mae.evaluate(predictions_reg)
r2 = evaluator_r2.evaluate(predictions_reg)

print("\n📊 Regression Model Performance:")
print(f"   RMSE: {rmse:.4f}")
print(f"   MAE: {mae:.4f}")
print(f"   R²: {r2:.4f}")

# COMMAND ----------

# Analyze predictions vs actual
predictions_reg_pd = predictions_reg.select("total_goals", "prediction").toPandas()

# Scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(predictions_reg_pd["total_goals"], predictions_reg_pd["prediction"], alpha=0.5)
plt.xlabel('Actual total goals')
plt.ylabel('Predicted total goals')
plt.title('Regression Model: Predicted vs Actual')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
display(plt.show())

# COMMAND ----------

#display(predictions_reg.select("prediction"))
#display(predictions_reg.select("total_goals"))
from pyspark.sql import functions as F

from pyspark.sql import functions as F

predictions_reg \
    .filter(F.round("prediction", 1) <= 1.5) \
    .select(F.round("prediction", 1).alias("prediction"),"home_team_name","away_team_name","total_goals") \
    .show()



# COMMAND ----------

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Save Models with MLflow

# COMMAND ----------

import mlflow
import mlflow.spark


# Save Regression Model
with mlflow.start_run(run_name="football_regressor"):
    mlflow.spark.log_model(model_reg, "model")
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)
    print("✅ Regression model saved to MLflow")

print("\n📊 View models: Left sidebar → Machine Learning → Experiments")