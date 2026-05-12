import pandas as pd

def find_outliers_info(df, column='quality'):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    info = {
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'outliers_count': len(outliers)
    }
    return info

def class_balance(df, column='quality_binary'):
    counts = df[column].value_counts()
    ratio = counts.get(1, 0) / counts.get(0, 1) if counts.get(0, 0) != 0 else float('inf')
    return counts, ratio

def feature_medians(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = ['quality', 'quality_binary']
    features = df.drop(columns=exclude_cols, errors='ignore')
    return features.median()