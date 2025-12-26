from sklearn.ensemble import RandomForestClassifier

def build_model(n_estimators: int = 300, max_depth=None, random_state: int = 42):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
