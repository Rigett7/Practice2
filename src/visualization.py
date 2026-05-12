import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_quality_distribution(df, column='quality'):
    plt.figure(figsize=(8, 5))
    sns.histplot(df[column], bins=6, kde=True, color='darkred')
    plt.title('Распределение качества красного вина (без выбросов)')
    plt.xlabel('Оценка качества')
    plt.ylabel('Частота')
    plt.tight_layout()
    plt.savefig('quality_distribution.png')
    plt.show()

def plot_class_balance(df, column='quality_binary'):
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df[column], palette=['blue', 'green'])
    plt.title('Баланс бинарных классов (0 – плохое, 1 – хорошее)')
    plt.xlabel('Класс')
    plt.ylabel('Количество')
    plt.xticks([0, 1], ['Плохое (0)', 'Хорошее (1)'])
    plt.tight_layout()
    plt.savefig('class_balance.png')
    plt.show()

def plot_quality_boxplot(df, column='quality'):
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=df[column], color='salmon')
    plt.title('Boxplot качества красного вина')
    plt.xlabel('Оценка качества')
    plt.tight_layout()
    plt.savefig('quality_boxplot.png')
    plt.show()

def plot_feature_distributions(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = ['quality', 'quality_binary']
    features = df.drop(columns=exclude_cols, errors='ignore')
    features.hist(bins=30, figsize=(15, 12), color='brown', edgecolor='black')
    plt.suptitle('Распределения признаков красного вина', fontsize=16)
    plt.tight_layout()
    plt.savefig('feature_distributions.png')
    plt.show()

def plot_correlation_matrix(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = ['quality', 'quality_binary']
    features = df.drop(columns=exclude_cols, errors='ignore')
    plt.figure(figsize=(12, 8))
    corr = features.corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title('Матрица корреляции признаков')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png')
    plt.show()