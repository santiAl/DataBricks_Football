# Databricks notebook source

# 1. Setup and Configuration


from pyspark.sql import functions as F
from pyspark.sql import Window
from pyspark.sql.types import *
from datetime import datetime

# Table names
GOLD_FEATURES_TABLE = "workspace.gold.match_features"
ML_READY_TABLE = "workspace.gold.ml_ready"

print(f"📊 Reading from: {GOLD_FEATURES_TABLE}")
print(f"💾 Writing to: {ML_READY_TABLE}")

# COMMAND ----------

# Read gold features table (all matches with interest scores)
df_gold = spark.table(GOLD_FEATURES_TABLE)

print(f"Total matches in gold: {df_gold.count()}")

# Show completed vs upcoming matches
completed = df_gold.filter(F.col("total_goals").isNotNull()).count()
upcoming = df_gold.filter(F.col("total_goals").isNull()).count()

print(f"Completed matches (with target): {completed}")
print(f"Upcoming matches (NULL target): {upcoming}")

display(df_gold.select(
    "match_id", "match_date", "home_team_name", "away_team_name",
    "total_goals", "is_high_scoring"
).limit(10))

# COMMAND ----------

# COMMAND ----------

# 3. Calculate Team Form Features (Last 5 Matches)
# For each team, calculate rolling averages from their last 5 matches


# Create a dataset with team-level match data (one row per team per match)
# This allows us to calculate form for each team individually

# Home team perspective
df_home = df_gold.select(
    F.col("match_id"),
    F.col("match_date"),
    F.col("home_team").alias("team_id"),
    F.col("home_team_name").alias("team_name"),
    F.lit("home").alias("venue"),
    F.col("goals_home").alias("goals_for"),
    F.col("goals_away").alias("goals_against"),
    F.col("home_shots_on_target").alias("shots_on_target"),
    F.col("home_corners").alias("corners"),
    F.col("away_goalkeeper_saves").alias("saves_forced"),  # Opponent's saves = our pressure
    F.col("home_fouls").alias("fouls"),
    F.col("home_red_cards").alias("red_cards"),
    # Win/loss
    F.when(F.col("goals_home") > F.col("goals_away"), 1).otherwise(0).alias("won")
)

# Away team perspective
df_away = df_gold.select(
    F.col("match_id"),
    F.col("match_date"),
    F.col("away_team").alias("team_id"),
    F.col("away_team_name").alias("team_name"),
    F.lit("away").alias("venue"),
    F.col("goals_away").alias("goals_for"),
    F.col("goals_home").alias("goals_against"),
    F.col("away_shots_on_target").alias("shots_on_target"),
    F.col("away_corners").alias("corners"),
    F.col("home_goalkeeper_saves").alias("saves_forced"),
    F.col("away_fouls").alias("fouls"),
    F.col("away_red_cards").alias("red_cards"),
    # Win/loss
    F.when(F.col("goals_away") > F.col("goals_home"), 1).otherwise(0).alias("won")
)

# Combine both perspectives
df_team_matches = df_home.union(df_away)

print(f"✅ Created team-level match dataset: {df_team_matches.count()} rows (2x matches)")


# Calculate rolling form (last 5 matches) for each team
# Window: partition by team, order by date, look at previous 5 matches

window_last5 = Window.partitionBy("team_id").orderBy("match_date").rowsBetween(-5, -1)

df_team_form = df_team_matches.withColumn(
    "avg_goals_last5",
    F.avg("goals_for").over(window_last5)
).withColumn(
    "avg_shots_on_target_last5",
    F.avg("shots_on_target").over(window_last5)
).withColumn(
    "avg_corners_last5",
    F.avg("corners").over(window_last5)
).withColumn(
    "avg_saves_forced_last5",
    F.avg("saves_forced").over(window_last5)
).withColumn(
    "avg_fouls_last5",
    F.avg("fouls").over(window_last5)
).withColumn(
    "red_cards_last5",
    F.sum("red_cards").over(window_last5)
).withColumn(
    "win_rate_last5",
    F.avg("won").over(window_last5)
).withColumn(
    "matches_played_last5",
    F.count("match_id").over(window_last5)
)

print("✅ Calculated last 5 matches form for each team")

window_last = Window.partitionBy("team_id").orderBy("match_date").rowsBetween(-1, -1)

df_team_form = df_team_form.withColumn(
    "goals_last",
    F.first("goals_for").over(window_last)
).withColumn(
    "shots_on_target_last",
    F.first("shots_on_target").over(window_last)
).withColumn(
    "corners_last",
    F.first("corners").over(window_last)
).withColumn(
    "saves_forced_last",
    F.first("saves_forced").over(window_last)
).withColumn(
    "fouls_last",
    F.first("fouls").over(window_last)
).withColumn(
    "red_cards_last",
    F.first("red_cards").over(window_last)
)



# COMMAND ----------

# 4. Calculate Season Performance (Overall Averages)

# For each team, calculate season-long averages
# Group by team and calculate cumulative stats up to each match

window_season = Window.partitionBy("team_id").orderBy("match_date").rowsBetween(Window.unboundedPreceding, -1)

df_team_season = df_team_form.withColumn(
    "season_avg_goals",
    F.avg("goals_for").over(window_season)
).withColumn(
    "season_avg_shots_on_target",
    F.avg("shots_on_target").over(window_season)
).withColumn(
    "season_avg_corners",
    F.avg("corners").over(window_season)
).withColumn(
    "season_matches_played",
    F.count("match_id").over(window_season)
)

print("✅ Calculated season performance for each team")

display(df_team_season.filter(F.col("team_name") == "River Plate").select(
    "match_date", "team_name", "goals_for",
    "avg_goals_last5", "season_avg_goals", "win_rate_last5","match_id"
).orderBy("match_date").limit(10))


# COMMAND ----------

# 5. Calculate Head-to-Head History


def calculate_h2h_features(df_gold):
    """
    Calculate head-to-head statistics for each match
    Uses ALL previous meetings between the two teams
    """
    
    # Self-join to find previous matches between same teams
    # For each match, find all previous matches where these teams played each other
    
    df_matches = df_gold.select(
        "match_id", "match_date",
        "home_team", "away_team",
        "total_goals", "total_shots_on_target", "total_corners"
    )
    
    # Alias for self-join
    df_current = df_matches.alias("current")
    df_history = df_matches.alias("history")
    
    # Join condition: same teams (in any order) AND history is before current match
    h2h_matches = df_current.join(
        df_history,
        (
            # Same teams (home/away or away/home)
            (
                ((F.col("current.home_team") == F.col("history.home_team")) & 
                 (F.col("current.away_team") == F.col("history.away_team"))) |
                ((F.col("current.home_team") == F.col("history.away_team")) & 
                 (F.col("current.away_team") == F.col("history.home_team")))
            ) &
            # History match is before current match
            (F.col("history.match_date") < F.col("current.match_date"))
        ),
        "left"
    )
    
    # Aggregate H2H stats
    h2h_stats = h2h_matches.groupBy("current.match_id").agg(
        F.avg("history.total_goals").alias("h2h_avg_total_goals"),
        F.avg("history.total_shots_on_target").alias("h2h_avg_total_shots"),
        F.avg("history.total_corners").alias("h2h_avg_total_corners"),
        F.count("history.match_id").alias("h2h_matches_count")
    )
    
    return h2h_stats

# COMMAND ----------

# Calculate H2H for all matches
df_h2h = calculate_h2h_features(df_gold)

print("✅ Calculated head-to-head statistics")
print(f"   Matches with H2H history: {df_h2h.filter(F.col('h2h_matches_count') > 0).count()}")
print(f"   Matches without H2H history: {df_h2h.filter(F.col('h2h_matches_count') == 0).count()}")

display(df_h2h.filter(F.col("h2h_matches_count") == 0).orderBy(F.desc("h2h_matches_count")).limit(10))

# COMMAND ----------

# 7. Join All Features Together

# Start with base match data
df_ml = df_gold.select(
    "match_id",
    "match_date",
    "home_team",
    "home_team_name",
    "away_team", 
    "away_team_name",
    "league",
    "state",
    # Targets (NULL for upcoming matches)
    "total_goals",
    "is_high_scoring"
)

print(f"Starting with {df_ml.count()} matches")


# Join home team form features
df_home_features = df_team_season.filter(F.col("venue") == "home").select(
    F.col("match_id"),
    F.col("avg_goals_last5").alias("home_avg_goals_last5"),
    F.col("avg_shots_on_target_last5").alias("home_avg_shots_on_target_last5"),
    F.col("avg_corners_last5").alias("home_avg_corners_last5"),
    F.col("avg_saves_forced_last5").alias("home_avg_saves_forced_last5"),
    F.col("avg_fouls_last5").alias("home_avg_fouls_last5"),
    F.col("red_cards_last5").alias("home_red_cards_last5"),
    F.col("win_rate_last5").alias("home_win_rate_last5"),
    F.col("matches_played_last5").alias("home_matches_played_last5"),
    F.col("goals_last").alias("home_goals_last"),
    F.col("shots_on_target_last").alias("home_shots_on_target_last"),
    F.col("corners_last").alias("home_corners_last"),
    F.col("saves_forced_last").alias("home_saves_forced_last"),
    F.col("fouls_last").alias("home_fouls_last"),
    F.col("red_cards_last").alias("home_red_cards_last"),
    F.col("season_avg_goals").alias("home_season_avg_goals"),
    F.col("season_avg_shots_on_target").alias("home_season_avg_shots_on_target"),
    F.col("season_avg_corners").alias("home_season_avg_corners"),
    F.col("season_matches_played").alias("home_season_matches_played")
)

df_ml = df_ml.join(df_home_features, "match_id", "left")
print(f"✅ Joined home team features")


# Join away team form features
df_away_features = df_team_season.filter(F.col("venue") == "away").select(
    F.col("match_id"),
    F.col("avg_goals_last5").alias("away_avg_goals_last5"),
    F.col("avg_shots_on_target_last5").alias("away_avg_shots_on_target_last5"),
    F.col("avg_corners_last5").alias("away_avg_corners_last5"),
    F.col("avg_saves_forced_last5").alias("away_avg_saves_forced_last5"),
    F.col("avg_fouls_last5").alias("away_avg_fouls_last5"),
    F.col("red_cards_last5").alias("away_red_cards_last5"),
    F.col("win_rate_last5").alias("away_win_rate_last5"),
    F.col("matches_played_last5").alias("away_matches_played_last5"),
    F.col("goals_last").alias("away_goals_last"),
    F.col("shots_on_target_last").alias("away_shots_on_target_last"),
    F.col("corners_last").alias("away_corners_last"),
    F.col("saves_forced_last").alias("away_saves_forced_last"),
    F.col("fouls_last").alias("away_fouls_last"),
    F.col("red_cards_last").alias("away_red_cards_last"),
    F.col("season_avg_goals").alias("away_season_avg_goals"),
    F.col("season_avg_shots_on_target").alias("away_season_avg_shots_on_target"),
    F.col("season_avg_corners").alias("away_season_avg_corners"),
    F.col("season_matches_played").alias("away_season_matches_played")
)

df_away_features = df_team_season.filter(F.col("venue") == "away").select(
    F.col("match_id"),
    F.col("avg_goals_last5").alias("away_avg_goals_last5"),
    F.col("avg_shots_on_target_last5").alias("away_avg_shots_on_target_last5"),
    F.col("avg_corners_last5").alias("away_avg_corners_last5"),
    F.col("avg_saves_forced_last5").alias("away_avg_saves_forced_last5"),
    F.col("avg_fouls_last5").alias("away_avg_fouls_last5"),
    F.col("red_cards_last5").alias("away_red_cards_last5"),
    F.col("win_rate_last5").alias("away_win_rate_last5"),
    F.col("matches_played_last5").alias("away_matches_played_last5"),
    F.col("goals_last").alias("away_goals_last"),
    F.col("shots_on_target_last").alias("away_shots_on_target_last"),
    F.col("corners_last").alias("away_corners_last"),
    F.col("saves_forced_last").alias("away_saves_forced_last"),
    F.col("fouls_last").alias("away_fouls_last"),
    F.col("red_cards_last").alias("away_red_cards_last"),
    F.col("season_avg_goals").alias("away_season_avg_goals"),
    F.col("season_avg_shots_on_target").alias("away_season_avg_shots_on_target"),
    F.col("season_avg_corners").alias("away_season_avg_corners"),
    F.col("season_matches_played").alias("away_season_matches_played")
)

df_ml = df_ml.join(df_away_features, "match_id", "left")
print(f"✅ Joined away team features")


# Join H2H features
df_ml = df_ml.join(df_h2h, df_ml.match_id == df_h2h.match_id, "left").drop(df_h2h.match_id)
print(f"✅ Joined head-to-head features")

from pyspark.sql import functions as F


df_ml = df_ml.withColumn("combined_avg_goals_last5",F.col("home_avg_goals_last5") + F.col("away_avg_goals_last5"))
df_ml = df_ml.withColumn("combined_goals_last",F.col("home_goals_last") + F.col("away_goals_last"))
df_ml = df_ml.withColumn("combined_avg_shots_on_target_last5",F.col("home_avg_shots_on_target_last5") + F.col("away_avg_shots_on_target_last5"))
df_ml = df_ml.withColumn("combined_shots_on_target_last",F.col("home_shots_on_target_last") + F.col("away_shots_on_target_last"))
df_ml = df_ml.withColumn("combined_season_avg_goals",F.col("home_season_avg_goals") + F.col("away_season_avg_goals"))

print(f"✅ Added features")
                      


# COMMAND ----------

# 8. Handle Missing Values

# Fill missing H2H values with 0 (teams never played before)
df_ml = df_ml.fillna(0, subset=[
    "h2h_avg_total_goals",
    "h2h_avg_total_shots", 
    "h2h_avg_total_corners",
    "h2h_matches_count"
])


print("✅ Handled missing values")

# Note: Form features (last5, season) left as NULL if team doesn't have history
# This is intentional - models can handle this or we can impute later


# COMMAND ----------

# 9. Data Quality Checks


print("🔍 ML-Ready Dataset Summary:\n")
print(f"Total matches: {df_ml.count()}")
print(f"Total features: {len(df_ml.columns)}")

# Check for nulls in key features
null_counts = df_ml.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c) 
    for c in df_ml.columns if c not in ["total_goals", "is_high_scoring"]
]).collect()[0].asDict()

print("\n📊 Null counts in features:")
for col, count in sorted(null_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
    if count > 0:
        print(f"   {col}: {count} nulls")



# COMMAND ----------

# Sample Data Review


print("📋 Sample Trainable Matches:\n")
display(
    df_ml.select(
        "match_date", "home_team_name", "away_team_name",
        "home_avg_goals_last5", "away_avg_goals_last5",
        "home_win_rate_last5", "away_win_rate_last5",
        "h2h_matches_count",
        "total_goals", "is_high_scoring"
    ).orderBy(F.desc("match_date")).limit(10)
)



# COMMAND ----------

# 11. Save to ML-Ready Table

# Write to gold ML-ready table (overwrite - this is derived from gold.match_features)
df_ml.write.format("delta").mode("overwrite").saveAsTable(ML_READY_TABLE)

print(f"✅ Successfully saved to {ML_READY_TABLE}")

# Verify
df_verify = spark.table(ML_READY_TABLE)
print(f"\n📊 ML-Ready Table:")
print(f"   Total records: {df_verify.count()}")
print(f"   Total columns: {len(df_verify.columns)}")