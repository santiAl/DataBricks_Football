# Databricks notebook source

# **Purpose:** Fetch detailed match statistics from API and create enriched dataset
# MAGIC **Process:**
# 1. Read completed matches from bronze layer
# 2. Identify matches without statistics (incremental processing)
# 3. Fetch statistics from API with rate limiting (4 req/sec)
# 4. Parse and flatten statistics into wide format
# 5. Save to silver layer Delta table
# MAGIC **Designed to run:** Daily scheduled job


# 1. Setup and Configuration

import requests
import json
import time
from pyspark.sql import functions as F
from pyspark.sql.types import *

# API Configuration
API_KEY = "e753ad18f9msh47572cc7b17f170p1ce235jsn590bd39f17d8"  # TODO: Move to Databricks Secrets
API_HOST = "football-highlights-api.p.rapidapi.com"
RATE_LIMIT_DELAY = 0.25  # 4 requests per second = 0.25 seconds between calls

# Table names
BRONZE_TABLE = "workspace.bronze_raw.matches"
SILVER_TABLE = "workspace.silver.match_statistics"

# COMMAND ----------

# COMMAND ----------

# Read bronze layer Delta table
df_bronze = spark.table(BRONZE_TABLE)

print(f"Total matches in bronze: {df_bronze.count()}")

# Filter only completed matches
df_completed = df_bronze.filter(
    F.col("state").isin(
        "Finished",
        "Finished Match",
        "Finished after penalties",
        "Finished after extra time"
    ))


print(f"Total completed matches: {df_completed.count()}")
display(df_completed)


# COMMAND ----------

# 3. Identify Matches Needing Statistics


# Check if silver table exists
try:
    df_existing = spark.table(SILVER_TABLE)
    existing_match_ids = [row.match_id for row in df_existing.select("match_id").distinct().collect()]
    print(f"Found {len(existing_match_ids)} matches already processed in silver layer")
except:
    print("Silver table doesn't exist yet - will process all completed matches")
    existing_match_ids = []

# Get matches that need statistics (including team IDs for matching)
df_to_process = df_completed.filter(~F.col("match_id").isin(existing_match_ids))
matches_to_fetch = df_to_process.select("match_id", "home_team", "away_team").collect()

print(f"\n🎯 Matches to process: {len(matches_to_fetch)}")
if len(matches_to_fetch) > 0:
    print(f"📊 Estimated API calls: {len(matches_to_fetch)}")
    print(f"⏱️  Estimated time: ~{len(matches_to_fetch) * RATE_LIMIT_DELAY:.1f} seconds")


# MAGIC %md

# COMMAND ----------

# 4. Fetch Statistics from API

def fetch_match_statistics(match_id):
    """
    Fetch statistics for a single match from API
    
    Returns: (success: bool, data: dict or None)
    """
    url = f"https://{API_HOST}/statistics/{match_id}"
    headers = {
        'x-rapidapi-key': API_KEY,
        'x-rapidapi-host': API_HOST
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            return True, response.json()
        else:
            print(f"⚠️  Match {match_id}: API returned status {response.status_code}")
            return False, None
            
    except Exception as e:
        print(f"❌ Match {match_id}: Error - {str(e)}")
        return False, None


def parse_statistics_to_wide_format(match_id, home_team_id, away_team_id, stats_response):
    """
    Parse nested statistics JSON into flat dictionary (wide format)
    
    Input: 
        - match_id: Match identifier
        - home_team_id: Home team ID from bronze table
        - away_team_id: Away team ID from bronze table
        - stats_response: API response with team statistics
    Output: Dictionary with home_* and away_* prefixed columns
    """
    result = {"match_id": match_id}
    
    if not stats_response or len(stats_response) < 2:
        return None
    
    # Match teams by ID (don't assume order)
    home_stats = None
    away_stats = None
    
    for team_data in stats_response:
        team_id = team_data["team"]["id"]
        if team_id == home_team_id:
            home_stats = team_data
        elif team_id == away_team_id:
            away_stats = team_data
    
    if not home_stats or not away_stats:
        print(f"   ⚠️  Could not match teams by ID")
        return None
    
    # Parse home team statistics
    for stat in home_stats["statistics"]:
        stat_name = stat["displayName"].lower().replace(" ", "_").replace("'", "")
        value = stat["value"]
        result[f"home_{stat_name}"] = float(value) if isinstance(value, (int, float)) else value
    
    # Parse away team statistics
    for stat in away_stats["statistics"]:
        stat_name = stat["displayName"].lower().replace(" ", "_").replace("'", "")
        value = stat["value"]
        result[f"away_{stat_name}"] = float(value) if isinstance(value, (int, float)) else value
    
    return result


# COMMAND ----------

# 5. Process Matches with Rate Limiting

statistics_data = []
successful = 0
failed = 0

print("🚀 Starting to fetch statistics...\n")

for idx, match in enumerate(matches_to_fetch, 1):
    match_id = match.match_id
    
    print(f"[{idx}/{len(matches_to_fetch)}] Processing match ID: {match_id} (Teams: {match.home_team} vs {match.away_team})")
    
    # Fetch statistics
    success, stats_response = fetch_match_statistics(match_id)
    
    if success:
        # Parse to wide format (match teams by ID)
        parsed_stats = parse_statistics_to_wide_format(
            match_id, 
            match.home_team,  # home team ID
            match.away_team,  # away team ID
            stats_response
        )
        
        if parsed_stats:
            statistics_data.append(parsed_stats)
            successful += 1
            print(f"   ✅ Success")
        else:
            failed += 1
            print(f"   ⚠️  Failed to parse response")
    else:
        failed += 1
        # Error already printed in fetch function
    
    # Rate limiting - wait between requests (except for last one)
    if idx < len(matches_to_fetch):
        time.sleep(RATE_LIMIT_DELAY)
    
    print()  # Blank line for readability

print(f"\n📊 Processing Complete!")
print(f"✅ Successful: {successful}")
print(f"❌ Failed: {failed}")


# COMMAND ----------

# 6. Create DataFrame and Save to Silver Layer


if len(statistics_data) > 0:
    
    # Convert to Spark DataFrame
    # Let Spark infer schema from the data
    df_statistics = spark.createDataFrame(statistics_data)
    
    print(f"📋 Created DataFrame with {df_statistics.count()} rows and {len(df_statistics.columns)} columns")
    print("\n📊 Sample statistics:")
    display(df_statistics.limit(5))
    
    # Join with match metadata from bronze
    df_enriched = df_to_process.join(
        df_statistics,
        on="match_id",
        how="inner"
    )
    
    print(f"\n🔗 Enriched DataFrame ready: {df_enriched.count()} rows")
    
 # Check if silver table exists
    try:
        df_existing = spark.table(SILVER_TABLE)
        table_exists = True
        print(f"📋 Silver table exists - using MERGE operation")
    except:
        table_exists = False
        print(f"📋 Silver table doesn't exist - creating it")
    
    if table_exists:
        # MERGE operation (upsert) - prevents duplicates
        from delta.tables import DeltaTable
        
        silver_delta = DeltaTable.forName(spark, SILVER_TABLE)
        
        # Merge logic: match on match_id
        silver_delta.alias("target").merge(
            df_enriched.alias("source"),
            "target.match_id = source.match_id"
        ).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
        
        print(f"✅ Successfully merged {df_enriched.count()} matches into {SILVER_TABLE}")
    else:
        # Create table for first time
        df_enriched.write.format("delta").mode("overwrite").saveAsTable(SILVER_TABLE)
        print(f"✅ Created silver table with {df_enriched.count()} matches")
    
else:
    print("⚠️  No new statistics to save")


# COMMAND ----------

# 7. Verification and Summary


# Read and display current silver table
try:
    df_silver = spark.table(SILVER_TABLE)
    
    print("📊 Silver Layer Summary:")
    print(f"   Total matches with statistics: {df_silver.count()}")
    print(f"   Total columns: {len(df_silver.columns)}")
    print(f"\n🏆 Sample columns:")
    print(df_silver.columns[:20])  # Show first 20 columns
    
    print(f"\n📈 Latest processed matches:")
    display(df_silver.orderBy(F.col("match_date").desc()).limit(10))
    
except Exception as e:
    print(f"⚠️  Could not read silver table: {str(e)}")


# 8. Data Quality Checks


if 'df_enriched' in locals() and df_enriched.count() > 0:
    
    print("🔍 Data Quality Checks:\n")
    
    # Check for nulls in key statistics
    key_stats = ['home_expected_goals', 'away_expected_goals', 'home_possession', 'away_possession']
    
    for stat in key_stats:
        if stat in df_enriched.columns:
            null_count = df_enriched.filter(F.col(stat).isNull()).count()
            print(f"   {stat}: {null_count} nulls")
    
    # Check possession adds to ~1.0
    if 'home_possession' in df_enriched.columns and 'away_possession' in df_enriched.columns:
        df_check = df_enriched.withColumn(
            "total_possession", 
            F.col("home_possession") + F.col("away_possession")
        )
        avg_total = df_check.select(F.avg("total_possession")).collect()[0][0]
        print(f"\n   Average total possession: {avg_total:.3f} (should be ~1.0)")
    
    print("\n✅ Data quality checks complete!")
