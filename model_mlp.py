from sklearn.neural_network import MLPClassifier

def build_model(hidden_layer_sizes=(64, 32), max_iter: int = 1000, random_state: int = 42):
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=max_iter,
        random_state=random_state,
    )
