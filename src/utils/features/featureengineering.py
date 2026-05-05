"""Feature engineering, selection, and data splitting utilities."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression


def data_split(df: pd.DataFrame, ratios: list) -> list[pd.DataFrame]:
    """
    Separates a pandas DataFrame into 3 datasets, *train*, *validation* and
    *test* according to the specifics ratios.

    Args:
        df: DataFrame to be splitted;
        ratios: ratios of train, validation and test (e.g. [0.7, 0.2, 0.1]);
    """
    assert sum(ratios) == 1.0, "Ratios must sum 1."

    n = len(df)

    train_end = int(n * ratios[0])
    val_end = int(n * (ratios[0] + ratios[1]))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    return train, val, test


def feature_selection(
    df: pd.DataFrame,
    method: str,
    target: str,
    rf_params: dict,
    consider_iron_conc: bool,
    n_features: int,
) -> list:
    """
    Selects the top *n_features* according to 4 metrics: Pearson and Spearman
    correlation, Mutual Information and Random Forest feature importance. It
    can use two different methods: "rank", where the features are ranked on
    each metric, the average ranking per feature is calculated and the ones
    with lowest rankes are selected; and "vote" where only features on the top
    *n_features* of at least two metrics are selected.

    Args:
        df: pandas DataFrame with processed data;
        method: method used to select the features, can either be "rank" or
            "vote";
        target: target variable name;
        rf_params: parameters of the Random Forest model used for feature
            importance;
        consider_iron_conc: indicates if the feature "% Iron Concentrate"
            should be considered on the possibly selected features;
        n_features: number of features to be selected.

    Returns:
        selected_features: list with the selected features
    """

    df_diff = df.diff().dropna()

    to_drop = [target]
    if not consider_iron_conc and "% Iron Concentrate" in df_diff.columns:
        to_drop.append("% Iron Concentrate")

    X = df_diff.drop(columns=to_drop)
    y = df_diff[target]

    # Correlation metrics
    pearson = X.corrwith(y, method="pearson").abs()
    spearman = X.corrwith(y, method="spearman").abs()

    # Mutual information
    mi_scores = pd.Series(
        mutual_info_regression(X, y, random_state=42), index=X.columns
    )

    # Random Forest feature importance
    rf = RandomForestRegressor(**rf_params)
    rf.fit(X, y)
    rf_importance = pd.Series(rf.feature_importances_, index=X.columns)

    # Comparing the values found by each method
    scores = pd.DataFrame(
        {
            "pearson": pearson,
            "spearman": spearman,
            "mi": mi_scores,
            "rf": rf_importance,
        }
    )
    try:
        if method == "rank":
            rankings = scores.rank(ascending=False)
            selected_features = (
                rankings.mean(axis=1).nsmallest(n_features).index.to_list()
            )
            selected_features.append(target)

        elif method == "vote":
            votes = pd.DataFrame(
                False, index=scores.index, columns=scores.columns
            )

            for coluna in scores.columns:
                top_features_metric = scores[coluna].nlargest(n_features).index
                votes.loc[top_features_metric, coluna] = True

            votes["Total_votes"] = votes.sum(axis=1)
            approved_features = votes[votes["Total_votes"] >= 2]
            selected_features = approved_features.index.tolist()
            selected_features.append(target)

        else:
            raise ValueError(
                f"Method '{method}' not recognized. Use 'rank' or 'vote'."
            )

    except ValueError as e:
        print(f"Invalid method selected: {e}")

    return selected_features


def save_selected_feat_to_list(selected_feat: list, txt_path: str) -> None:
    """
    Saves selected features on a txt file.

    Args:
        selected_feat: selected_features from the chosen selection method
        txt_path: path of the txt file where the features names will be saved
    """
    with open(txt_path, "w", encoding="utf-8") as f:
        for feature in selected_feat:
            f.write(f"{feature}\n")


def load_features_from_txt(filepath: str) -> list[str]:
    """
    Read and load the features names from a txt file.

    Args:
        filepath: path to the txt file to be read.

    Returns:
        features: list of features read from the txt file.
    """
    with open(filepath, encoding="utf-8") as f:
        features = [line.strip() for line in f.readlines()]
    return features
