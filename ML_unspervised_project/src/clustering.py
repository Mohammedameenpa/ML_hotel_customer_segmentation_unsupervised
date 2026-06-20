from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    DBSCAN
)


def train_kmeans(
        X,
        n_clusters
):

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    return model, labels


def train_hierarchical(X, n_clusters):
    model = AgglomerativeClustering(
        n_clusters=n_clusters
    )

    labels = model.fit_predict(X)

    return labels


def train_dbscan(
        X,
        eps=0.5,
        min_samples=5
):

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    labels = model.fit_predict(X)

    return model, labels