import pandas as pd # type: ignore
import numpy as np

df = pd.read_excel('surprises2 (1).xlsx', sheet_name='Sheet1', index_col='observation_date')

print(df.head())
print(df.columns)

#Keeps only those columns
#Converts values to numeric
#Turns any invalid values to NaN
surprise_cols = [
    'CPI_Surprise',
    'EMS_Surprise',
    'UNEMP_Surprise',
    'INDPROD_Surprise'
]

# 5-year rolling
rolling_window = 60

df = df[surprise_cols].copy()

for col in surprise_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

#INDPROD needed to be reproduce, so drops it now
surprise_cols = ['CPI_Surprise', 'EMS_Surprise', 'UNEMP_Surprise']

for col in surprise_cols:
    
    # create new vars for pos and neg
    pos_z_col = col.replace('_Surprise', '_Pos_Z')
    neg_z_col = col.replace('_Surprise', '_Neg_Z')
    df[pos_z_col] = np.nan
    df[neg_z_col] = np.nan

    raw = df[col]

    #Only uses positive surprises
    pos_mask = raw > 0
    pos_vals = raw[pos_mask]
    
    #expanding window
    pos_mean = pos_vals.rolling(window=rolling_window, min_periods=1).mean()
    pos_std = pos_vals.rolling(window=rolling_window, min_periods=1).std()

    #calc z-score
    pos_z = (pos_vals - pos_mean) / pos_std

    #Stores results only where values are positive
    df.loc[pos_mask, pos_z_col] = pos_z.values

    #for neg, same idea
    neg_mask = raw < 0
    neg_vals = raw[neg_mask]
    neg_mean = neg_vals.rolling(window=rolling_window, min_periods=1).mean()
    neg_std = neg_vals.rolling(window=rolling_window, min_periods=1).std()
    neg_z = (neg_vals - neg_mean) / neg_std
    df.loc[neg_mask, neg_z_col] = neg_z.values

    #Replace all missing values (NaN) with 0
    df[pos_z_col] = df[pos_z_col].fillna(0)
    df[neg_z_col] = df[neg_z_col].fillna(0)


print(df.head(10))

df.to_csv('surprise_standardized_5Y.csv')