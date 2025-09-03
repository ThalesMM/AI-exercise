import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class GLVQCustom(BaseEstimator, ClassifierMixin):
    def __init__(self, prototypes_per_class=1, learning_rate=0.01, max_iter=100):
        self.prototypes_per_class = prototypes_per_class
        self.learning_rate = learning_rate
        self.max_iter = max_iter

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_features = X.shape[1]

        # Inicializa protótipos e rótulos
        prototypes_list = []
        self.prototype_labels_ = []

        for c in self.classes_:
            Xc = X[y == c]
            idx = np.random.choice(Xc.shape[0], self.prototypes_per_class, replace=False)
            selected = Xc[idx]
            if hasattr(selected, "toarray"):
                selected = selected.toarray()
            prototypes_list.append(selected)
            self.prototype_labels_.extend([c] * self.prototypes_per_class)

        self.prototypes_ = np.vstack(prototypes_list)
        self.prototype_labels_ = np.array(self.prototype_labels_)

        # Treinamento LVQ1 com shuffle
        for epoch in range(self.max_iter):
            n_samples = X.shape[0]
            perm = np.random.permutation(n_samples)

            for xi_raw, yi in zip(X[perm], y[perm]):
                # garante vetor denso 1D
                if hasattr(xi_raw, "toarray"):
                    xi = xi_raw.toarray().ravel()
                else:
                    xi = xi_raw

                # Cálculo de distâncias
                dists = np.linalg.norm(self.prototypes_ - xi, axis=1)

                # Índices de protótipos corretos e incorretos
                idx_correct = np.where(self.prototype_labels_ == yi)[0]
                idx_wrong = np.where(self.prototype_labels_ != yi)[0]
                if len(idx_correct) == 0 or len(idx_wrong) == 0:
                    continue

                # Protótipo mais próximo correto (j)
                j = idx_correct[np.argmin(dists[idx_correct])]

                # Atualização LVQ1 puro (somente vencedor)
                if yi == self.prototype_labels_[j]:
                    self.prototypes_[j] += self.learning_rate * (xi - self.prototypes_[j])
                else:
                    self.prototypes_[j] -= self.learning_rate * (xi - self.prototypes_[j])


        return self

    def predict(self, X):
        preds = []
        for xi_raw in X:
            if hasattr(xi_raw, "toarray"):
                xi = xi_raw.toarray().ravel()
            else:
                xi = xi_raw
            dists = np.linalg.norm(self.prototypes_ - xi, axis=1)
            idx = np.argmin(dists)
            preds.append(self.prototype_labels_[idx])
        return np.array(preds)
