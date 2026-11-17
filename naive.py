


import numpy as np

X = np.load("X_laguna.npy")
y = np.load("y_laguna.npy")

np.random.seed(42)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)

split_idx = int(len(X) * 0.8)
train_idx, test_idx = indices[:split_idx], indices[split_idx:]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

class NaiveBayesLaguna:
    def __init__(self, k=1.0):
        self.k = k
        self.priors = {}
        self.likelihoods = {}
        self.classes = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        vocab_size = 3

        for c in self.classes:
            self.priors[c] = np.sum(y == c) / float(n_samples)

        for c in self.classes:
            X_c = X[y == c]
            total_elements = X_c.size
            self.likelihoods[c] = {}

            for feat_idx in range(n_features):
                self.likelihoods[c][feat_idx] = {}
                for val in range(vocab_size):
                    count_val = np.sum(X_c[:, feat_idx] == val)
                    prob = (count_val + self.k) / (total_elements + (self.k * vocab_size))
                    self.likelihoods[c][feat_idx][val] = prob

    def predict_proba(self, x):
        posteriors = {}
        for c in self.classes:
            likelihood = 1.0
            for feat_idx, val in enumerate(x):
                prob = self.likelihoods[c][feat_idx].get(val, 1e-6)
                likelihood *= prob
            posteriors[c] = likelihood * self.priors[c]

        evidence = sum(posteriors.values())
        if evidence == 0:
            return {c: 1.0 / len(self.classes) for c in self.classes}
            
        return {c: posteriors[c] / evidence for c in self.classes}

    def predict(self, X):
        preds = []
        for x in X:
            probs = self.predict_proba(x)
            best_class = max(probs, key=probs.get)
            preds.append(best_class)
        return np.array(preds)

def compute_metrics(y_true, y_pred):
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    classes = np.unique(y_true)
    f1_scores = []
    
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
        
    macro_f1 = np.mean(f1_scores)
    return {"accuracy": accuracy, "macro_f1": macro_f1}

model = NaiveBayesLaguna(k=1.0)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
metrics = compute_metrics(y_test, y_pred)

print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
print(f"Macro F1: {metrics['macro_f1']:.4f}")