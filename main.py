from src.data_preparation import load_data, check_missing, add_binary_quality, remove_outliers_iqr
from src.analysis import find_outliers_info, class_balance, feature_medians
from src.visualization import (
    plot_quality_distribution,
    plot_class_balance,
    plot_quality_boxplot,
    plot_feature_distributions,
    plot_correlation_matrix
)

def main():
    df = load_data('winequality-red.csv')

    check_missing(df)

    df = add_binary_quality(df)

    outliers_info = find_outliers_info(df, 'quality')
    print(f"25-й процентиль: {outliers_info['Q1']:.2f}, 75-й процентиль: {outliers_info['Q3']:.2f}")
    print(f"Межквартильный размах (IQR): {outliers_info['IQR']:.2f}")
    print(f"Диапазон выбросов: от {outliers_info['lower_bound']:.2f} до {outliers_info['upper_bound']:.2f}")
    print(f"Количество выбросов по качеству: {outliers_info['outliers_count']}")

    df_clean, lb, ub, removed = remove_outliers_iqr(df, 'quality')
    print(f"Размер после удаления выбросов: {df_clean.shape}")

    plot_quality_distribution(df_clean)
    plot_class_balance(df_clean)
    plot_quality_boxplot(df_clean)

    medians = feature_medians(df_clean)
    print("\nМедианы признаков:")
    print(medians)

    counts, ratio = class_balance(df_clean)
    print("\nКоличество образцов по классам:")
    print(counts)
    print(f"Соотношение (хорошее/плохое): {ratio:.2f}")


    plot_feature_distributions(df_clean)
    plot_correlation_matrix(df_clean)

    print("\nВсе графики сохранены в текущей папке.")

if __name__ == "__main__":
    main()