import pandas as pd
import os

#Creating paths to csv files
DATA_DIR     = os.path.join(os.path.dirname(__file__), '..', 'data')
WATER_IN     = os.path.join(DATA_DIR, 'Result.csv')
HOUSING_IN   = os.path.join(DATA_DIR, 'housing_zillow.csv')
WATER_OUT    = os.path.join(DATA_DIR, 'water_clean.csv')
HOUSING_OUT  = os.path.join(DATA_DIR, 'housing_clean.csv')

# Water quality variables that I will be using.
FEATURE_MAP = {
    'Lead':          'lead',
    'Acidity, (H+)': 'ph_acidity',   
    'PFOA ion':      'pfoa',
}

# Pesticide is another one of my variables, but it includes 4 values:
PESTICIDE_COMPOUNDS = ['Atrazine', 'Chlorpyrifos', 'Carbofuran', 'Metolachlor']


def clean_water(path):
    df = pd.read_csv(path, low_memory=False)

    nj = df[df['Location_StatePostalCode'] == 'NJ'].copy()
    nj = nj[nj['Location_CountyName'].notna()]
    nj = nj[nj['Location_CountyName'] != 'Unspecified']

    nj['year'] = pd.to_datetime(nj['Activity_StartDate'], errors='coerce').dt.year
    nj['Result_Measure'] = pd.to_numeric(nj['Result_Measure'], errors='coerce')
    nj = nj.dropna(subset=['year', 'Result_Measure'])
    nj['year'] = nj['year'].astype(int)
    nj = nj[nj['Result_Measure'] >= 0]

    rows = []

    # Standard features
    for raw_name, clean_name in FEATURE_MAP.items():
        sub = nj[nj['Result_Characteristic'] == raw_name][
            ['Location_CountyName', 'year', 'Result_Measure']].copy()
        sub.columns = ['county', 'year', 'value']
        sub['feature'] = clean_name
        # Remove outliers from data
        q1, q3 = sub['value'].quantile([0.25, 0.75])
        sub = sub[sub['value'] <= q3 + 3 * (q3 - q1)]
        rows.append(sub)

    # Pesticide index average
    pest = nj[nj['Result_Characteristic'].isin(PESTICIDE_COMPOUNDS)][
        ['Location_CountyName', 'year', 'Result_Measure']].copy()
    pest.columns = ['county', 'year', 'value']
    pest['feature'] = 'pesticide_index'
    q1, q3 = pest['value'].quantile([0.25, 0.75])
    pest = pest[pest['value'] <= q3 + 3 * (q3 - q1)]
    rows.append(pest)

    out = pd.concat(rows, ignore_index=True)
    return out

#Cleaning the housing data
def clean_housing(path):
    df = pd.read_csv(path)
    nj = df[df['State'] == 'NJ'].copy()

    # Date columns are formatted M/DD/YYYY 
    date_cols = [c for c in nj.columns if '/' in c]
    long = nj[['RegionName'] + date_cols].melt(
        id_vars='RegionName', var_name='date', value_name='home_value')
    long['year'] = pd.to_datetime(long['date'], format='%m/%d/%Y').dt.year
    long = long.dropna(subset=['home_value'])

    # Average monthly values and median homes
    annual = long.groupby(['RegionName', 'year'])['home_value'].mean().reset_index()
    annual.columns = ['county', 'year', 'home_value']
    annual['home_value'] = annual['home_value'].round(2)
    return annual


def main():
    water = clean_water(WATER_IN)
    housing = clean_housing(HOUSING_IN)
    water.to_csv(WATER_OUT, index=False)
    housing.to_csv(HOUSING_OUT, index=False)

if __name__ == '__main__':
    main()
print("Step 1 Done!")
