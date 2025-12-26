from sklearn.neighbors import KNeighborsClassifier

def build_model(n_neighbors: int = 5, weights: str = "uniform"):
    return KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
