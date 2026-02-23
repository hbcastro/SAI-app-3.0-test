import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor


def feature_selection(
    df: pd.DataFrame,
    method: str,
    target: str,
    rf_params: dict,
    consider_iron_conc: bool,
    n_features: int,
) -> pd.DataFrame:
    """
    Selects the top *n_features* according to 4 metrics: Pearson and Spearman correlation,
    Mutual Information and Random Forest feature importance. It can use two different
    methods: "rank", where the features are ranked on each metric, the average
    ranking per feature is calculated and the ones with lowest rankes are selected;
    and "vote" where only features on the top *n_features* of at least two metrics
    are selected.

    Args:
        df: pandas DataFrame with processed data;
        method: method used to select the features, can either be "rank" or "vote";
        target: target variable name;
        rf_params: Parameters of the Random Forest model used for feature importance;
        consider_iron_conc: Indicates if the feature "% Iron Concentrate" should be considered
            on the possibly selected features;
        n_features: number of features to be selected.

    Returns:
        df_selected: pandas DataFrame with only the selected features.
    """

    df_diff = df.diff().dropna()

    corr_w_target_pearson = abs(
        df_diff.corr(method="pearson")[target].to_frame(name="Pearson Corr (abs)")
    )

    corr_w_target_spearman = abs(
        df_diff.corr(method="spearman")[target].to_frame(name="Spearman Corr (abs)")
    )

    # Using the same features/lags to calculate Mutual Information score
    X = df_diff.drop(columns=[target])
    y = df_diff[target]

    mi_scores = mutual_info_regression(X, y, random_state=42)

    corr_w_target_MI = pd.DataFrame(mi_scores, index=X.columns, columns=["MI Score"])

    # Comparing the values found by each method
    corr_w_target = pd.concat(
        [corr_w_target_pearson, corr_w_target_spearman, corr_w_target_MI], axis=1
    )

    # Using a RandomForest regressor to measure feature importance
    if consider_iron_conc:
        X = df_diff.drop(columns=[target])
        corr_w_target = corr_w_target.drop(index=[target])
    else:
        X = df_diff.drop(columns=[target, "% Iron Concentrate"])
        corr_w_target = corr_w_target.drop(index=[target, "% Iron Concentrate"])
    y = df_diff[target]

    rf_selector = RandomForestRegressor(**rf_params)

    rf_selector.fit(X, y)

    importances = pd.DataFrame(
        {"feature": X.columns, "importance": rf_selector.feature_importances_}
    )
    importances = importances.set_index("feature")

    df_consensual = pd.concat([corr_w_target, importances], axis=1)
    rankings = df_consensual.rank(ascending=False)
    df_consensual["Mean_Rank"] = rankings.mean(axis=1)

    selected_features = (
        df_consensual.sort_values("Mean_Rank").head(n_features).index.tolist()
    )

    df_selected = df[selected_features]
    return df_selected

