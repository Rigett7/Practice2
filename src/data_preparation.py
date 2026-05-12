import pandas as pd

def load_data(filename, folder='data'):
    filepath = f"{folder}/{filename}"
    df = pd.read_csv(filepath, sep=';')
    print(f"Данные загружены из '{filepath}', размер: {df.shape}")
    return df

def check_missing(df):
    missing = df.isnull().sum()
    if missing.any():
        print("Обнаружены пропуски:\n", missing[missing > 0])
    else:
        print("Пропущенных значений нет.")
    return missing

def add_binary_quality(df):
    df['quality_binary'] = (df['quality'] >= 6).astype(int)
    return df

def remove_outliers_iqr(df, column='quality', multiplier=1.5):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    df_clean = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)].copy()
    print(f"Границы выбросов по '{column}': [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"Количество удалённых выбросов: {len(outliers)}")
    return df_clean, lower_bound, upper_bound, len(outliers)