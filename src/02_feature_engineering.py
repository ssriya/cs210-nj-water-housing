import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data')
WATER_PATH  = os.path.join(DATA_DIR, 'water_clean.csv')
HOUSING_PATH= os.path.join(DATA_DIR, 'housing_clean.csv')
MERGED_OUT  = os.path.join(DATA_DIR, 'merged_data.csv')

# All 4 variables
CONTAMINANT_FEATURES = ['lead', 'ph_acidity', 'pfoa', 'pesticide_index']

#Aggreagating the water variables
def aggregate_water(df):
   
    agg = df.groupby(['county', 'year', 'feature'])['value'].mean().reset_index()
    pivot = agg.pivot_table(
        index=['county', 'year'], columns='feature', values='value').reset_index()
    pivot.columns.name = None
    return pivot

#Computing the water quality score
def compute_wqs(df, feat_cols):
    normed = pd.DataFrame(
        MinMaxScaler().fit_transform(df[feat_cols]),
        columns=feat_cols, index=df.index)
    # Invert: all features are contaminants (high = bad)
    for c in feat_cols:
        normed[c] = 1 - normed[c]
    df['water_quality_score'] = normed.mean(axis=1).round(4)
    return df

#Merging the datasets
def merge_datasets(water_wide, housing):
    df = pd.merge(water_wide, housing, on=['county', 'year'], how='inner')
    feat_cols = [c for c in df.columns if c not in ['county', 'year', 'home_value']]

    # Fill missing values with median for PFAS
    missing = df[feat_cols].isnull().sum().sum()
    for col in feat_cols:
        df[col] = df[col].fillna(df[col].median())
    df = df.dropna(subset=['home_value'])
    return df, feat_cols


def main():
    water   = pd.read_csv(WATER_PATH)
    housing = pd.read_csv(HOUSING_PATH)

    water_wide       = aggregate_water(water)
    df, feat_cols    = merge_datasets(water_wide, housing)
    df               = compute_wqs(df, feat_cols)

    df.to_csv(MERGED_OUT, index=False)
    


if __name__ == '__main__':
    main()
print("Step 2 Done!")