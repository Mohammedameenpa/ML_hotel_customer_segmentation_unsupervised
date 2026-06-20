from sklearn.decomposition import PCA

from src.preprocessing import (
    clean_data,
    handle_missing_values,
    create_preprocessor
)

from src.feature_engineering import (
    feature_engineering
)


def run_pipeline(df):

    # Cleaning
    df = clean_data(df)

    # Missing Values
    df = handle_missing_values(df)

    # Feature Engineering
    df = feature_engineering(df)

    # Preprocessing
    preprocessor = create_preprocessor(df)

    X_processed = preprocessor.fit_transform(df)

    # Convert sparse matrix
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    # PCA
    pca = PCA(
        n_components=0.95,
        random_state=42
    )

    X_pca = pca.fit_transform(
        X_processed
    )

    return (
        df,
        X_processed,
        X_pca,
        preprocessor,
        pca
    )
