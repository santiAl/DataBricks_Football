# Databricks notebook source
# 1. Setup and Configuration


from pyspark.sql import functions as F
from pyspark.sql.types import *

# Table names
SILVER_TABLE = "workspace.silver.match_statistics"
GOLD_TABLE = "workspace.gold.match_features"

print(f"📊 Reading from: {SILVER_TABLE}")
print(f"💾 Writing to: {GOLD_TABLE}")

# COMMAND ----------

# 2. Read Silver Layer Data and Identify New Matches

# Read silver table
df_silver = spark.table(SILVER_TABLE)

# Filter only completed matches (state = "Ended")
df_completed = df_silver.filter(F.col("state").isin(
        "Finished",
        "Finished Match",
        "Finished after penalties",
        "Finished after extra time"
    ))

print(f"Total matches in silver: {df_silver.count()}")
print(f"Completed matches in silver: {df_completed.count()}")

# Check if gold table exists and get already processed matches
try:
    df_existing_gold = spark.table(GOLD_TABLE)
    existing_match_ids = [row.match_id for row in df_existing_gold.select("match_id").distinct().collect()]
    print(f"Matches already in gold: {len(existing_match_ids)}")
    
    # Filter to only new matches
    df_to_process = df_completed.filter(~F.col("match_id").isin(existing_match_ids))
    
except:
    print("Gold table doesn't exist yet - will process all matches")
    df_to_process = df_completed
    existing_match_ids = []

matches_to_process = df_to_process.count()
print(f"\n🎯 New matches to process: {matches_to_process}")

if matches_to_process == 0:
    print("✅ No new matches to process - gold table is up to date!")
    dbutils.notebook.exit("No new matches to process")

display(df_to_process.limit(5))

# COMMAND ----------

# Calculate total goals
df_with_targets = df_to_process.withColumn(
    "total_goals",
    F.coalesce(F.col("goals_home"), F.lit(0)) + 
    F.coalesce(F.col("goals_away"), F.lit(0))
)

# Create high-scoring binary target
df_with_targets = df_with_targets.withColumn(
    "is_high_scoring",
    F.when(F.col("total_goals") >= 3, 1).otherwise(0)
)

print("✅ Calculated predictable targets")
display(df_with_targets.select(
    "match_id", "home_team_name", "away_team_name",
    "goals_home", "goals_away", "total_goals", "is_high_scoring"
).limit(10))



# COMMAND ----------

print("📊 Target Distribution:\n")

# High-scoring distribution
print("High-Scoring Classification:")
df_with_targets.groupBy("is_high_scoring").count().orderBy("is_high_scoring").show()

# Total goals distribution
print("\nTotal Goals Distribution:")
df_with_targets.groupBy("total_goals").count().orderBy("total_goals").show()

# Calculate percentage
total_matches = df_with_targets.count()
high_scoring_matches = df_with_targets.filter(F.col("is_high_scoring") == 1).count()
percentage = (high_scoring_matches / total_matches * 100) if total_matches > 0 else 0

print(f"\n🎯 Summary:")
print(f"   Total matches: {total_matches}")
print(f"   High-scoring matches (3+ goals): {high_scoring_matches} ({percentage:.1f}%)")
print(f"   Low-scoring matches (0-2 goals): {total_matches - high_scoring_matches} ({100-percentage:.1f}%)")

# COMMAND ----------

df_enriched = df_with_targets.withColumn(
    "total_shots_on_target",
    F.coalesce(F.col("home_shots_on_target"), F.lit(0.0)) + 
    F.coalesce(F.col("away_shots_on_target"), F.lit(0.0))
).withColumn(
    "total_corners",
    F.coalesce(F.col("home_corners"), F.lit(0.0)) + 
    F.coalesce(F.col("away_corners"), F.lit(0.0))
).withColumn(
    "goal_difference",
    F.abs(F.col("goals_home") - F.col("goals_away"))
).withColumn(
    "is_draw",
    F.when(F.col("goals_home") == F.col("goals_away"), 1).otherwise(0)
).withColumn(
    "is_home_win",
    F.when(F.col("goals_home") > F.col("goals_away"), 1).otherwise(0)
).withColumn(
    "is_away_win",
    F.when(F.col("goals_away") > F.col("goals_home"), 1).otherwise(0)
)

print("✅ Added secondary metrics for analysis")

# COMMAND ----------

df_final = df_enriched.select(
    # Match identifiers
    "match_id",
    "match_date",
    "home_team",
    "home_team_name",
    "away_team",
    "away_team_name",
    "league",
    "state",
    "goals_home",
    "goals_away",
    "ingestion_timestamp",
    
    # All original statistics (home team) - keeping for potential feature engineering later
    "home_expected_goals",
    "home_expected_assists",
    "home_shots_on_target",
    "home_shots_off_target",
    "home_shots_accuracy",
    "home_shots_within_penalty_area",
    "home_shots_outside_penalty_area",
    "home_blocked_shots",
    "home_big_chances_created",
    "home_attacks",
    "home_possession",
    "home_corners",
    "home_fouls",
    "home_free_kicks",
    "home_offsides",
    "home_yellow_cards",
    "home_red_cards",
    "home_goalkeeper_saves",
    "home_total_passes",
    "home_successful_passes",
    "home_failed_passes",
    "home_passes_own_half",
    "home_passes_opposition_half",
    "home_passes_into_final_third",
    "home_key_passes",
    "home_crosses",
    "home_successful_crosses",
    "home_long_passes",
    "home_successful_long_passes",
    "home_backward_passes",
    "home_tackles",
    "home_successful_tackles",
    "home_interceptions",
    "home_clearances",
    "home_dribbles",
    "home_successful_dribbles",
    "home_aerial_duels",
    "home_successful_aerial_duels",
    "home_throw-ins",
    "home_goal_kicks",
    
    # All original statistics (away team)
    "away_expected_goals",
    "away_expected_assists",
    "away_shots_on_target",
    "away_shots_off_target",
    "away_shots_accuracy",
    "away_shots_within_penalty_area",
    "away_shots_outside_penalty_area",
    "away_blocked_shots",
    "away_big_chances_created",
    "away_attacks",
    "away_possession",
    "away_corners",
    "away_fouls",
    "away_free_kicks",
    "away_offsides",
    "away_yellow_cards",
    "away_red_cards",
    "away_goalkeeper_saves",
    "away_total_passes",
    "away_successful_passes",
    "away_failed_passes",
    "away_passes_own_half",
    "away_passes_opposition_half",
    "away_passes_into_final_third",
    "away_key_passes",
    "away_crosses",
    "away_successful_crosses",
    "away_long_passes",
    "away_successful_long_passes",
    "away_backward_passes",
    "away_tackles",
    "away_successful_tackles",
    "away_interceptions",
    "away_clearances",
    "away_dribbles",
    "away_successful_dribbles",
    "away_aerial_duels",
    "away_successful_aerial_duels",
    "away_throw-ins",
    "away_goal_kicks",
    
    # Calculated metrics
    "total_goals",
    "total_shots_on_target",
    "total_corners",
    "goal_difference",
    "is_draw",
    "is_home_win",
    "is_away_win",
    
    # PRIMARY ML TARGETS
    "is_high_scoring",  # Classification target (0 or 1)
)

print(f"✅ Final dataset prepared with {df_final.count()} matches and {len(df_final.columns)} columns")

# COMMAND ----------

 # 8. Save to Gold Layer (Append Mode)


# Append new matches to gold table
df_final.write.format("delta").mode("append").saveAsTable(GOLD_TABLE)

print(f"✅ Successfully appended {matches_to_process} new matches to {GOLD_TABLE}")

# Verify
df_gold = spark.table(GOLD_TABLE)
print(f"\n📊 Gold Table Summary:")
print(f"   Total records: {df_gold.count()}")
print(f"   Total columns: {len(df_gold.columns)}")

# COMMAND ----------

# COMMAND ----------

# MAGIC ## 9. Final Validation

# COMMAND ----------

print("🔍 Final Gold Table Sample:\n")
display(
    df_gold.select(
        "match_date", "home_team_name", "away_team_name",
        "goals_home", "goals_away",
        "total_goals", "is_high_scoring"
    )
    .orderBy(F.desc("match_date"))
    .limit(20)
)