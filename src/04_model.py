import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os, json

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

MERGED_PATH  = os.path.join(DATA_DIR, 'merged_data.csv')
RESULTS_PATH = os.path.join(OUTPUT_DIR, 'model_results.txt')
JSON_PATH    = os.path.join(OUTPUT_DIR, 'dashboard_data.json')

sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams['figure.dpi'] = 130
plt.rcParams['savefig.bbox'] = 'tight'

BLUE   = '#2563EB'
ORANGE = '#EA580C'
GREEN  = '#16A34A'

MODEL_COLORS = {
    'Linear Regression': BLUE,
    'Decision Tree':     ORANGE,
    'Random Forest':     GREEN,
}


WATER_FEATURES = ['lead', 'ph_acidity', 'pesticide_index', 'pfoa', 'water_quality_score']


def evaluate(name, y_true, y_pred):
    return {
        'model': name,
        'R2':   round(float(r2_score(y_true, y_pred)), 4),
        'MAE':  round(float(mean_absolute_error(y_true, y_pred)), 0),
        'RMSE': round(float(mean_squared_error(y_true, y_pred) ** 0.5), 0),
    }


def build_features(df):
    
    county_dummies = pd.get_dummies(df['county'], prefix='county', drop_first=True)
    X = pd.concat([df[WATER_FEATURES + ['year']], county_dummies], axis=1)
    X = X.astype(float)
    return X, X.columns.tolist()


def plot_actual_vs_predicted(y_test, preds):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    for ax, (name, y_pred) in zip(axes, preds.items()):
        r2 = r2_score(y_test, y_pred)
        ax.scatter(y_test / 1000, y_pred / 1000,
                   alpha=0.55, s=28, color=MODEL_COLORS[name], edgecolors='none')
        mn = min(y_test.min(), y_pred.min()) / 1000
        mx = max(y_test.max(), y_pred.max()) / 1000
        ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.8, label='Perfect fit')
        ax.set_xlabel('Actual ($K)\n[Real Zillow ZHVI values]', fontsize=9)
        ax.set_ylabel('Predicted ($K)\n[Calculated by model]', fontsize=9)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
        ax.set_title(f'{name}\nR2 = {r2:.4f}', fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
    fig.suptitle('Actual (Real Zillow) vs. Predicted (Model) Home Values — NJ Counties',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_08_actual_vs_predicted.png'))
    plt.close(fig)
    


def plot_coefficients(lr, feature_names):
    coef_df = pd.DataFrame({'feature': feature_names, 'coef': lr.coef_})
    coef_df = coef_df[coef_df['feature'].isin(WATER_FEATURES)]
    coef_df = coef_df.reindex(coef_df['coef'].abs().sort_values().index)
    colors = ['#16A34A' if c > 0 else '#DC2626' for c in coef_df['coef']]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coef_df['feature'].str.replace('_', ' ').str.title(),
            coef_df['coef'], color=colors, edgecolor='white')
    ax.axvline(0, color='black', linewidth=0.9)
    ax.set_title('Linear Regression B Coefficients (Water Variables)\n'
                 'Green = positive effect on home value | Red = negative effect\n'
                 '(year + county controls used in model but not shown here)',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('B Coefficient')
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_09_coefficients.png'), bbox_inches='tight')
    plt.close(fig)
    


def plot_model_comparison(results):
    names  = [r['model'] for r in results]
    colors = [MODEL_COLORS[n] for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    bars = axes[0].bar(names, [r['R2'] for r in results], color=colors, edgecolor='white', width=0.55)
    axes[0].set_title('R2: 3rd col is ideal', fontweight='bold')
    axes[0].set_ylabel('R2 (coefficient of determination)')
    axes[0].tick_params(axis='x', rotation=12, labelsize=9)
    for bar, r in zip(bars, results):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f'{r["R2"]:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    bars = axes[1].bar(names, [r['MAE']/1000 for r in results], color=colors, edgecolor='white', width=0.55)
    axes[1].set_title('MAE: 3rd col is ideal', fontweight='bold')
    axes[1].set_ylabel('Mean Absolute Error ($ thousands)')
    axes[1].tick_params(axis='x', rotation=12, labelsize=9)
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
    for bar, r in zip(bars, results):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'${r["MAE"]/1000:,.0f}K', ha='center', va='bottom', fontsize=9, fontweight='bold')

    bars = axes[2].bar(names, [r['RMSE']/1000 for r in results], color=colors, edgecolor='white', width=0.55)
    axes[2].set_title('RMSE: 3rd col is ideal', fontweight='bold')
    axes[2].set_ylabel('Root Mean Square Error ($ thousands)')
    axes[2].tick_params(axis='x', rotation=12, labelsize=9)
    axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
    for bar, r in zip(bars, results):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'${r["RMSE"]/1000:,.0f}K', ha='center', va='bottom', fontsize=9, fontweight='bold')

    fig.suptitle('Model Comparison: Linear Regression vs. Decision Tree vs. Random Forest',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_10_model_comparison.png'))
    plt.close(fig)


def plot_feature_importance(rf, feature_names):
    
    imp = pd.DataFrame({'feature': feature_names, 'importance': rf.feature_importances_})
    county_total = imp[imp['feature'].str.startswith('county_')]['importance'].sum()
    keep = imp[~imp['feature'].str.startswith('county_')].copy()
    if county_total > 0:
        keep = pd.concat([keep,
            pd.DataFrame([{'feature': 'County (combined)', 'importance': county_total}])
        ], ignore_index=True)
    keep = keep.sort_values('importance', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(keep['feature'].str.replace('_', ' ').str.title(),
            keep['importance'], color=GREEN, edgecolor='white')
    ax.set_title('Random Forest Feature Importances\n'
                 'Contribution of each feature to predicting home value\n'
                 '(20 county dummies summed)',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Feature Importance')
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_11_feature_importance.png'), bbox_inches='tight')
    plt.close(fig)
   


def main():
    
    df = pd.read_csv(MERGED_PATH)
   

    X, all_feats = build_features(df)
    y = df['home_value']   

    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    

    #Linear Regression Model
   
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    res_lr = evaluate('Linear Regression', y_test, y_pred_lr)
    res_lr['CV_R2'] = round(float(cross_val_score(lr, X, y, cv=5, scoring='r2').mean()), 4)
    
    # Decision Tree Model
   
    dt = DecisionTreeRegressor(max_depth=8, random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    res_dt = evaluate('Decision Tree', y_test, y_pred_dt)
    res_dt['CV_R2'] = round(float(cross_val_score(dt, X, y, cv=5, scoring='r2').mean()), 4)
    
    #Random Forest Model
    
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    res_rf = evaluate('Random Forest', y_test, y_pred_rf)
    res_rf['CV_R2'] = round(float(cross_val_score(rf, X, y, cv=5, scoring='r2').mean()), 4)
   
    all_results = [res_lr, res_dt, res_rf]
    best = max(all_results, key=lambda r: r['R2'])
   
    # Correlational Analysis with only water variables
    
    corr_data = []
    for f in WATER_FEATURES:
        r = float(df[f].corr(df['home_value']))
        note = 'calculated' if f == 'water_quality_score' else 'observed'
        
        corr_data.append({'feature': f.replace('_', ' ').title(), 'r': round(r, 4), 'source': note})

    # Plots for all models
   
    preds = {
        'Linear Regression': y_pred_lr,
        'Decision Tree':     y_pred_dt,
        'Random Forest':     y_pred_rf,
    }
    plot_actual_vs_predicted(y_test, preds)
    plot_coefficients(lr, all_feats)
    plot_model_comparison(all_results)
    plot_feature_importance(rf, all_feats)

    # Printing the equation witht the county dummies
   
    for f in WATER_FEATURES:
        coef = lr.coef_[all_feats.index(f)]
        sign = '+' if coef >= 0 else '-'
        
   

    # Results saved as text
    lines = [
        "  MODEL COMPARISON",
    ]
    for r in all_results:
        lines += [
            f"  {r['model']}",
            f"    R2   = {r['R2']}  ({r['R2']*100:.1f}% variance explained)",
            f"    CV R2= {r['CV_R2']}",
            f"    MAE  = ${r['MAE']:,.0f}",
            f"    RMSE = ${r['RMSE']:,.0f}",
            "",
        ]
    lines += [
        "  Linear Regression Equation (water variables shown):",
        f"  Housing Price = {lr.intercept_:,.0f}",
    ]
    for f in WATER_FEATURES:
        coef = lr.coef_[all_feats.index(f)]
        sign = '+' if coef >= 0 else '-'
        lines.append(f"      {sign} {abs(coef):,.0f} x ({f.replace('_',' ').title()})")
    lines.append("      + (year and county controls)")
    lines.append("      + e")
    lines += ["", "  Correlational Analysis (water vs home value):"]
    for f in WATER_FEATURES:
        note = "[calculated]" if f == 'water_quality_score' else "[observed]"
        lines.append(f"    {f:30s}  r = {df[f].corr(df['home_value']):+.4f}  {note}")

    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
 

    # Pushing to json file dashboard
    yearly = df.groupby('year').agg(
        avg_home_value=('home_value', 'mean'),
        avg_lead=('lead', 'mean'),
        avg_pesticide=('pesticide_index', 'mean'),
        avg_pfoa=('pfoa', 'mean'),
        avg_wqs=('water_quality_score', 'mean')
    ).reset_index().round(4)

    county_summary = df.groupby('county').agg(
        avg_home_value=('home_value', 'mean'),
        avg_wqs=('water_quality_score', 'mean')
    ).reset_index().sort_values('avg_home_value', ascending=False).round(2)
    county_summary['county'] = county_summary['county'].str.replace(' County', '')

    #Water corefficients
    coef_data = []
    for f in WATER_FEATURES:
        c = lr.coef_[all_feats.index(f)]
        coef_data.append({'feature': f.replace('_', ' ').title(), 'coef': round(float(c), 2)})

    # Random Forest 
    rf_imp_list = []
    for f in WATER_FEATURES + ['year']:
        i = rf.feature_importances_[all_feats.index(f)]
        rf_imp_list.append({'feature': f.replace('_', ' ').title(), 'importance': round(float(i), 4)})
    county_imp = sum(rf.feature_importances_[i] for i, name in enumerate(all_feats)
                     if name.startswith('county_'))
    rf_imp_list.append({'feature': 'County (combined)', 'importance': round(float(county_imp), 4)})
    rf_imp_list = sorted(rf_imp_list, key=lambda x: -x['importance'])

    dashboard_json = {
        'meta': {
            'n_observations': int(len(df)),
            'n_counties': int(df['county'].nunique()),
            'year_min': int(df['year'].min()),
            'year_max': int(df['year'].max()),
            'features': WATER_FEATURES + ['year', 'county_dummies (one-hot, 20)'],
        },
        'models': {r['model']: {'r2': r['R2'], 'mae': r['MAE'], 'rmse': r['RMSE'], 'cv_r2': r['CV_R2']} for r in all_results},
        'best_model': best['model'],
        'linear': {
            'intercept': round(float(lr.intercept_), 0),
            'coefficients': coef_data,
        },
        'rf_feature_importance': rf_imp_list,
        'correlations': corr_data,
        'yearly': yearly.to_dict(orient='records'),
        'counties': county_summary.to_dict(orient='records')
    }

    with open(JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(dashboard_json, f, indent=2)
   


if __name__ == '__main__':
    main()
print("Step 4 Done!")