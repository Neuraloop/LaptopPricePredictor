"""
train.py
--------
Reads laptop_data.csv, cleans & engineers features,
trains a GradientBoosting pipeline (best R² in the notebook),
and saves pipe.pkl + df.pkl for the Streamlit app.

Run:
    python train.py
"""

import pandas as pd
import numpy as np
import pickle
import re

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor


# ─────────────────────────────────────────────
# 1.  Load raw data
# ─────────────────────────────────────────────
df = pd.read_csv('laptop_data.csv', index_col=0)

# ─────────────────────────────────────────────
# 2.  Clean & engineer features
#     (mirrors the notebook exactly)
# ─────────────────────────────────────────────

# ── RAM ──────────────────────────────────────
df['Ram'] = df['Ram'].str.replace('GB', '').astype(int)

# ── Weight ───────────────────────────────────
df['Weight'] = df['Weight'].str.replace('kg', '').astype(float)

# ── Target: log of Price ─────────────────────
df['log_Price'] = np.log(df['Price'])

# ── Screen: touchscreen flag ─────────────────
df['Touchscreen'] = df['ScreenResolution'].apply(
    lambda x: 1 if 'Touchscreen' in str(x) else 0
)

# ── Screen: IPS flag ─────────────────────────
df['Ips'] = df['ScreenResolution'].apply(
    lambda x: 1 if 'IPS' in str(x) else 0
)

# ── Screen: PPI ──────────────────────────────
def extract_res(res_str):
    """Return (X_res, Y_res) from strings like '1920x1080'."""
    match = re.search(r'(\d+)x(\d+)', str(res_str))
    if match:
        return int(match.group(1)), int(match.group(2))
    return 1920, 1080

df[['X_res', 'Y_res']] = df['ScreenResolution'].apply(
    lambda x: pd.Series(extract_res(x))
)

df['Inches'] = df['Inches'].astype(float)
df['ppi'] = (((df['X_res'] ** 2) + (df['Y_res'] ** 2)) ** 0.5) / df['Inches']

# ── CPU brand ────────────────────────────────
df['Cpu brand'] = df['Cpu'].apply(lambda x: str(x).split()[0])
# Keep only top brands, group rest as 'Other'
top_cpu = ['Intel', 'AMD', 'Samsung']
df['Cpu brand'] = df['Cpu brand'].apply(
    lambda x: x if x in top_cpu else 'Other'
)

# ── Memory: HDD / SSD ────────────────────────
def parse_memory(mem):
    hdd = ssd = 0
    mem = str(mem).replace('1.0TB', '1024GB').replace('2.0TB', '2048GB') \
                  .replace('1TB', '1024GB').replace('2TB', '2048GB') \
                  .replace('3TB', '3072GB').replace('4TB', '4096GB')
    parts = mem.split('+')
    for part in parts:
        part = part.strip()
        size_match = re.search(r'(\d+)', part)
        if not size_match:
            continue
        size = int(size_match.group(1))
        if 'SSD' in part:
            ssd += size
        elif 'HDD' in part or 'Flash' in part or 'Hybrid' in part:
            hdd += size
    return hdd, ssd

df[['HDD', 'SSD']] = df['Memory'].apply(lambda x: pd.Series(parse_memory(x)))

# ── GPU brand ────────────────────────────────
df['Gpu brand'] = df['Gpu'].apply(lambda x: str(x).split()[0])
df = df[df['Gpu brand'] != 'ARM']   # tiny group – drop

# ── OS ───────────────────────────────────────
def simplify_os(os):
    os = str(os)
    if 'Windows' in os:
        return 'Windows'
    elif 'macOS' in os or 'Mac' in os:
        return 'Mac'
    elif 'Linux' in os or 'Chrome' in os or 'FreeBSD' in os:
        return 'Linux/Other'
    else:
        return 'No OS / Other'

df['os'] = df['OpSys'].apply(simplify_os)

# ── Final feature set ────────────────────────
FEATURES = ['Company', 'TypeName', 'Ram', 'Weight',
            'Touchscreen', 'Ips', 'ppi',
            'Cpu brand', 'HDD', 'SSD', 'Gpu brand', 'os']

TARGET = 'log_Price'

df_model = df[FEATURES + [TARGET]].copy().dropna()

X = df_model[FEATURES]
y = df_model[TARGET]

# ─────────────────────────────────────────────
# 3.  Build Pipeline (GradientBoosting — best R²)
# ─────────────────────────────────────────────
cat_cols = ['Company', 'TypeName', 'Cpu brand', 'Gpu brand', 'os']
num_cols = ['Ram', 'Weight', 'Touchscreen', 'Ips', 'ppi', 'HDD', 'SSD']

preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
    ('num', 'passthrough', num_cols),
])

pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', GradientBoostingRegressor(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42
    ))
])

pipe.fit(X, y)

# ─────────────────────────────────────────────
# 4.  Quick eval
# ─────────────────────────────────────────────
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipe, X, y, cv=5, scoring='r2')
print(f"Cross-val R²: {scores.mean():.4f} ± {scores.std():.4f}")

mae_scores = cross_val_score(pipe, X, y, cv=5, scoring='neg_mean_absolute_error')
print(f"Cross-val MAE (log scale): {-mae_scores.mean():.4f}")

# ─────────────────────────────────────────────
# 5.  Save artefacts
# ─────────────────────────────────────────────

# Save the cleaned df (for dropdowns in app)
df_save = df[FEATURES].copy().dropna()
with open('pipe.pkl', 'wb') as f:
    pickle.dump(pipe, f)
with open('df.pkl', 'wb') as f:
    pickle.dump(df_save, f)

print("\n✅  pipe.pkl and df.pkl saved successfully.")
