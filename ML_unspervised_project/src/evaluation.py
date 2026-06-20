from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

def evaluate_clusters(
        X,
        labels
):

    return {
        "Silhouette":
        silhouette_score(
            X,
            labels
        ),

        "Calinski":
        calinski_harabasz_score(
            X,
            labels
        ),

        "Davies":
        davies_bouldin_score(
            X,
            labels
        )
    }