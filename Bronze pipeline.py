# Databricks notebook source
# Create widgets for parameterization
dbutils.widgets.dropdown("mode", "DAILY", ["DAILY", "SEASON"], "Processing Mode")
dbutils.widgets.text("season", "2026", "Season Year")
dbutils.widgets.text("league_id", "109712", "League ID")

# Get parameter values
MODE = dbutils.widgets.get("mode")
SEASON = int(dbutils.widgets.get("season"))
LEAGUE_ID = int(dbutils.widgets.get("league_id"))

print(f"🎯 Running in {MODE} mode")
print(f"📅 Season: {SEASON}")
print(f"⚽ League ID: {LEAGUE_ID}")

# COMMAND ----------

import requests
import json
from datetime import datetime, timedelta
from pyspark.sql import functions as F
from pyspark.sql.types import *

# API Configuration
API_KEY = "e753ad18f9msh47572cc7b17f170p1ce235jsn590bd39f17d8"  # TODO: Move to Databricks Secrets
API_HOST = "football-highlights-api.p.rapidapi.com"

# Paths
VOLUME_PATH = f"/Volumes/workspace/bronze_raw/bronze_volume_json"
BRONZE_TABLE = "workspace.bronze_raw.matches"


# COMMAND ----------

def fetch_matches(league_id, season, date=None):
    """
    Fetch match data from API with pagination support
    
    Args:
        league_id: League identifier
        season: Season year
        date: Optional specific date in format YYYY-MM-DD (e.g., '2023-08-06')
    
    Returns:
        list: All matches from all pages combined
    """
    url = f"https://{API_HOST}/matches"
    
    headers = {
        'x-rapidapi-key': API_KEY,
        'x-rapidapi-host': API_HOST
    }
    
    all_matches = []
    offset = 0
    limit = 100  # API default/max limit
    
    print(f"🔄 Starting pagination...")
    
    while True:
        query_params = {
            'leagueId': league_id,
            'season': season,
            'limit': limit,
            'offset': offset
        }
        
        # Add date filter if provided (for DAILY mode)
        if date:
            query_params['date'] = date
        
        try:
            response = requests.get(url, headers=headers, params=query_params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                # Extract matches from response
                if 'data' in data and len(data['data']) > 0:
                    matches = data['data']
                    all_matches.extend(matches)
                    
                    print(f"   📄 Page {offset//limit + 1}: Retrieved {len(matches)} matches (total so far: {len(all_matches)})")
                    
                    # If we got fewer matches than the limit, we've reached the end
                    if len(matches) < limit:
                        print(f"✅ Pagination complete: {len(all_matches)} total matches")
                        break
                    
                    # Move to next page
                    offset += limit
                else:
                    # No more data
                    print(f"✅ Pagination complete: {len(all_matches)} total matches")
                    break
            else:
                raise Exception(f"API returned status {response.status_code}")
                
        except Exception as e:
            raise Exception(f"Failed to fetch matches at offset {offset}: {str(e)}")
    
    # Return in same format as before (with 'data' key)
    return {'data': all_matches}

# COMMAND ----------

print(f"🌐 Fetching data from API...")

if MODE == "DAILY":
    # Calculate yesterday's date
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    api_response = fetch_matches(LEAGUE_ID, SEASON, date=yesterday)
    print(f"📅 Fetching matches for date: {yesterday}")
else:
    # SEASON or CURRENT_SEASON mode: fetch all matches
    api_response = fetch_matches(LEAGUE_ID, SEASON)
    print(f"📅 Fetching all matches for season {SEASON}")

# Save raw JSON to volume (for backup/audit)
raw_filename = f"matches_{SEASON}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
raw_path = f"{VOLUME_PATH}/{raw_filename}"

dbutils.fs.put(
    raw_path,
    json.dumps(api_response),
    overwrite=True
)

print(f"✅ Raw data saved to: {raw_path}")

# COMMAND ----------

# Convert to DataFrame
df_raw = spark.read.json(raw_path)

# Explode data array
df_exploded = df_raw.select(F.explode(F.col("data")).alias("d"))

# Extract structured fields
df_structured = df_exploded.select(
    F.col("d.id").alias("match_id"),
    F.col("d.date").alias("match_date"),
    F.col("d.homeTeam.id").alias("home_team"),
    F.col("d.homeTeam.name").alias("home_team_name"),
    F.col("d.awayTeam.id").alias("away_team"),
    F.col("d.awayTeam.name").alias("away_team_name"),
    F.col("d.league.name").alias("league"),
    F.col("d.state.description").alias("state"),
    F.when(
        F.col("d.state.score.current").isNotNull(),
        F.split(F.col("d.state.score.current"), "-").getItem(0).cast("int")
    ).alias("goals_home"),
    F.when(
        F.col("d.state.score.current").isNotNull(),
        F.split(F.col("d.state.score.current"), "-").getItem(1).cast("int")
    ).alias("goals_away"),
    F.current_timestamp().alias("ingestion_timestamp")
)

print(f"📊 Parsed {df_structured.count()} matches from API")


# Data is already filtered by API based on mode
df_filtered = df_structured

if MODE == "DAILY":
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    print(f"📅 DAILY mode: Processed matches for {yesterday}")
elif MODE == "SEASON":
    print(f"📅 SEASON mode: Processed all {SEASON} season matches")
else:
    raise ValueError(f"Unknown mode: {MODE}. Use 'DAILY' or 'SEASON'")

matches_count = df_filtered.count()
print(f"🎯 Matches to process: {matches_count}")

if matches_count == 0:
    print("⚠️  No matches found for the selected criteria")
else:
    display(df_filtered)


# COMMAND ----------


if matches_count > 0:
    
    # Check if table exists
    try:
        df_existing = spark.table(BRONZE_TABLE)
        table_exists = True
        print(f"📋 Bronze table exists with {df_existing.count()} records")
    except:
        table_exists = False
        print(f"📋 Bronze table doesn't exist - will create it")
    
    if table_exists:
        # MERGE operation (upsert) - update existing matches, insert new ones
        from delta.tables import DeltaTable
        
        bronze_delta = DeltaTable.forName(spark, BRONZE_TABLE)
        
        # Merge logic: match on match_id
        bronze_delta.alias("target").merge(
            df_filtered.alias("source"),
            "target.match_id = source.match_id"
        ).whenMatchedUpdateAll(  # Update if match exists (state/score may change)
        ).whenNotMatchedInsertAll(  # Insert if new match
        ).execute()
        
        print(f"✅ Merged {matches_count} matches into bronze table")
        
    else:
        # Create table for first time
        df_filtered.write.format("delta").mode("overwrite").saveAsTable(BRONZE_TABLE)
        
        print(f"✅ Created bronze table with {matches_count} matches")

else:
    print("⚠️  No data to write to bronze table")

# COMMAND ----------

# Read final table and show summary
df_bronze = spark.table(BRONZE_TABLE)

print(f"\n📊 Bronze Table Summary:")
print(f"   Total matches: {df_bronze.count()}")
print(f"   Unique match IDs: {df_bronze.select('match_id').distinct().count()}")

# Show match state distribution
print(f"\n📈 Match States:")
df_bronze.groupBy("state").count().orderBy(F.desc("count")).show()

# Show recent matches
print(f"\n🕐 Most Recent Matches:")
display(df_bronze.orderBy(F.desc("match_date")).limit(10))