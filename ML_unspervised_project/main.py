# main.py

import os
import joblib
import pandas as pd

from src.pipeline import run_pipeline
from src.clustering import train_kmeans


def main():

    print("Loading Data...")

    df = pd.read_csv(
        r"C:\Users\HP ZBOOK\Downloads\hotel_bookings.csv"

    )

    print("Running Pipeline...")

    (
        df,
        X_processed,
        X_pca,
        preprocessor,
        pca
    ) = run_pipeline(df)

    print(f"Processed Shape: {X_processed.shape}")
    print(f"PCA Shape: {X_pca.shape}")

    # Final model selected from notebook
    optimal_k = 5

    print(
        f"Training KMeans with k={optimal_k}..."
    )

    kmeans_model, cluster_labels = train_kmeans(
        X_pca,
        optimal_k
    )

    # Add cluster labels
    df["Cluster"] = cluster_labels

    # Create output folders
    os.makedirs(
        "outputs/models",
        exist_ok=True
    )

    os.makedirs(
        "outputs/clusters",
        exist_ok=True
    )

    os.makedirs(
        "outputs/reports",
        exist_ok=True
    )

    print("Saving Models...")

    joblib.dump(
        preprocessor,
        "outputs/models/preprocessor.pkl"
    )

    joblib.dump(
        pca,
        "outputs/models/pca.pkl"
    )

    joblib.dump(
        kmeans_model,
        "outputs/models/best_cluster_model.pkl"
    )

    print("Saving Clustered Dataset...")

    df.to_csv(
        "outputs/clusters/hotel_clusters.csv",
        index=False
    )

    print("Saving Cluster Summary...")

    cluster_summary = (
        df["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_summary.columns = [
        "Cluster",
        "Count"
    ]

    cluster_summary.to_csv(
        "outputs/clusters/cluster_summary.csv",
        index=False
    )

    print("Saving Cluster Profile...")

    cluster_profile = (
        df.groupby("Cluster")
        .mean(numeric_only=True)
        .round(2)
    )

    cluster_profile.to_csv(
        "outputs/reports/cluster_profile.csv"
    )

    print("\nProject Executed Successfully!")
    print(
        "Outputs saved in outputs/ folder."
    )


if __name__ == "__main__":
    main()