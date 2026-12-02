import pandas as pd
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_dataset(loader):
    data = loader(as_frame=True)
    return data.data, data.target


def train_and_evaluate(X, y, dataset_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n=== Ket qua tren tap du lieu {dataset_name} ===")

    # 1. Decision Tree (ID3 - entropy)
    dt_model = DecisionTreeClassifier(criterion="entropy", random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)

    print("\n--- Decision Tree (ID3) ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_dt))
    print("Classification Report:")
    print(classification_report(y_test, y_pred_dt))

    # 2. K-Nearest Neighbors (k-NN, k=3)
    knn_model = KNeighborsClassifier(n_neighbors=3)
    knn_model.fit(X_train, y_train)
    y_pred_knn = knn_model.predict(X_test)

    print("\n--- k-Nearest Neighbors (k-NN, k=3) ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_knn):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_knn))
    print("Classification Report:")
    print(classification_report(y_test, y_pred_knn))


if __name__ == "__main__":
    X_iris, y_iris = load_dataset(load_iris)
    train_and_evaluate(X_iris, y_iris, "Iris")

    X_wine, y_wine = load_dataset(load_wine)
    train_and_evaluate(X_wine, y_wine, "Wine")
