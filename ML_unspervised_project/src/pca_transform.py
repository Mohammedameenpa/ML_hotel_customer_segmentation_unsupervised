from sklearn.decomposition import PCA

def apply_pca(X, variance=0.95):

    if hasattr(X, "toarray"):
        X = X.toarray()

    pca = PCA(
        n_components=variance,
        random_state=42
    )

    X_pca = pca.fit_transform(X)

    return X_pca, pca
    