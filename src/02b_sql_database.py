import pandas as pd
import sqlite3
import os
#making sure that the paths to the database are saves
DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

MERGED_PATH = os.path.join(DATA_DIR, 'merged_data.csv')
DB_PATH     = os.path.join(DATA_DIR, 'housing.db')
RESULTS_OUT = os.path.join(OUTPUT_DIR, 'sql_query_results.txt')


def run_query(conn, query):
    #Returning the result as a datagrame
    return pd.read_sql(query, conn)


def build_database(df):
   #loading the merged dataset to housing.db

    # fresh run to take out duplicated values
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)

    # merged table is called merged
    df.to_sql('merged', conn, index=False)

    
    conn.execute("""
        CREATE VIEW IF NOT EXISTS county_year_summary AS
        SELECT county, year, home_value,
               lead, ph_acidity, pesticide_index, pfoa,
               water_quality_score
        FROM merged
    """)
    conn.commit()
    return conn


def run_all_queries(conn):
#All queries used for the analysis of the dataset
    # Q1: top 5 most expensive counties (by average home value)
    q1 = """
        SELECT county,
               ROUND(AVG(home_value), 0) AS avg_home_value,
               ROUND(AVG(water_quality_score), 3) AS avg_wqs
        FROM merged
        GROUP BY county
        ORDER BY avg_home_value DESC
        LIMIT 5
    """

    # Q2: top 5 cleanest counties (highest avg WQS means  cleaner)
    q2 = """
        SELECT county,
               ROUND(AVG(water_quality_score), 3) AS avg_wqs,
               ROUND(AVG(home_value), 0) AS avg_home_value
        FROM merged
        GROUP BY county
        ORDER BY avg_wqs DESC
        LIMIT 5
    """

    # Q3: how does home value change over time across NJ?
    q3 = """
        SELECT year,
               ROUND(AVG(home_value), 0) AS avg_home_value,
               ROUND(AVG(lead), 4) AS avg_lead
        FROM merged
        GROUP BY year
        ORDER BY year
    """

    # Q4: county-years where lead is high and home value is high
    q4 = """
        SELECT county, year,
               ROUND(home_value, 0) AS home_value,
               ROUND(lead, 4) AS lead
        FROM merged
        WHERE lead > (SELECT AVG(lead) FROM merged)
          AND home_value > (SELECT AVG(home_value) FROM merged)
        ORDER BY home_value DESC
        LIMIT 10
    """

    # Q5: water quality vs price
    
    q5 = """
        SELECT county,
               ROUND(AVG(home_value), 0) AS avg_home_value,
               ROUND(AVG(water_quality_score), 3) AS avg_wqs,
               COUNT(*) AS n_years
        FROM merged
        GROUP BY county
        HAVING n_years >= 5
        ORDER BY avg_wqs DESC, avg_home_value DESC
    """

    queries = {
        'Q1: Top 5 most expensive counties':       q1,
        'Q2: Top 5 cleanest-water counties':       q2,
        'Q3: Statewide home value trend by year':  q3,
        'Q4: High-lead AND high-price county-years': q4,
        'Q5: Combined county ranking (WQS desc)':  q5,
    }

    results = {}
    for label, sql in queries.items():
        df = run_query(conn, sql)
        results[label] = df
    return results


def save_results(results):
    lines = [
 ]
    for label, df in results.items():
       
        lines.append(f"  {label}")
        lines.append(df.to_string(index=False))
        lines.append("")
    with open(RESULTS_OUT, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def main():
    df = pd.read_csv(MERGED_PATH)
    conn = build_database(df)
    results = run_all_queries(conn)
    save_results(results)
    conn.close()

if __name__ == '__main__':
    main()
print("Step 2b Done!")