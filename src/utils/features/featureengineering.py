import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from dvc.dvclogging import configure_logging
from data.io import save_df_as_parquet
import logging

def data_split(df: pd.DataFrame, ratios: list, filepaths: list) -> None:
    """
    Separates a pandas DataFrame into 3 datasets, *train*, *validation* and *test*
    according to the specifics ratios.

    Args:
        df: DataFrame to be splitted;
        ratios: ratios of train, validation and test (e.g. [0.7, 0.2, 0.1]);
        filepaths: paths to save datasets os train, validation and test.
    """
    assert sum(ratios) == 1.0, "Ratios must sum 1."
    
    n = len(df)
    
    train_end = int(n * ratios[0])
    val_end = int(n * (ratios[0] + ratios[1]))
    
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    save_df_as_parquet(train, filepaths[0])
    save_df_as_parquet(val, filepaths[1])
    save_df_as_parquet(test, filepaths[2])
    
    return train, val, test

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
        rf_params: parameters of the Random Forest model used for feature importance;
        consider_iron_conc: indicates if the feature "% Iron Concentrate" should be considered
            on the possibly selected features;
        n_features: number of features to be selected.

    Returns:
        df_selected: pandas DataFrame with only the selected features.
    """

    configure_logging()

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
        mutual_info_regression(X, y, random_state=42), 
        index=X.columns
    )

    # Random Forest feature importance
    rf = RandomForestRegressor(**rf_params)
    rf.fit(X, y)
    rf_importance = pd.Series(rf.feature_importances_, index=X.columns)

    # Comparing the values found by each method
    scores = pd.DataFrame({
        "pearson": pearson,
        "spearman": spearman,
        "mi": mi_scores,
        "rf": rf_importance
    })
    try:
        if method == "rank":
            rankings = scores.rank(ascending=False)
            selected_features = rankings.mean(axis=1).nsmallest(n_features).index
        
        elif method == "vote":
            votes = pd.DataFrame(False, index=scores.index, columns=scores.columns)

            for coluna in scores.columns:
                top_features_metric = scores[coluna].nlargest(n_features).index
                votes.loc[top_features_metric, coluna] = True

            votes['Total_votes'] = votes.sum(axis=1)
            approved_features = votes[votes['Total_votes'] >= 2]
            selected_features = approved_features.index.tolist()
        
        else:
            raise ValueError(f"Method '{method}' not recognized. Use 'rank' or 'vote'.")
    
    except ValueError as e:
        logging.error(f"Invalid method selected: {e}")
    
    df_selected = df[selected_features]
    return df_selected

