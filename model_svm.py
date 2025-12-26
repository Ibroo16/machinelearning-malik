from sklearn.svm import SVC

def build_model(kernel: str = "rbf", C: float = 1.0, gamma: str = "scale"):
    return SVC(kernel=kernel, C=C, gamma=gamma)
