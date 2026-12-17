"""
DMBI Winter 2024 - Practical implementations
Requirements:
    pip install numpy pandas matplotlib scikit-learn
Run:
    python dmbi_practicals.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn_extra.cluster import KMedoids  # Optional: pip install scikit-learn-extra

# Practical 3: Normalization
values = np.array([10, 12, 3, 6, 5, 25, 17, 100, 1000, 98, 11, 27, 78, 33, 9, 18, 23, 44, 690, 200], dtype=float)
vmin, vmax = values.min(), values.max()
minmax_01 = (values - vmin) / (vmax - vmin)
minmax_neg11 = -1 + 2 * minmax_01
zscore = (values - values.mean()) / values.std(ddof=0)
j = len(str(int(np.max(np.abs(values)))))
decimal_scaled = values / (10 ** j)
print("\\nPRACTICAL 3 - NORMALIZATION")
print(pd.DataFrame({"Original": values, "[0,1]": minmax_01, "[-1,1]": minmax_neg11,
                    "Z-score": zscore, "Decimal scaling": decimal_scaled}).round(4).to_string(index=False))

# Practical 4: Equi-depth binning (9 values per bin; sorted data)
data4 = np.array([13,15,16,16,19,20,20,21,22,22,25,25,25,25,30,33,33,35,35,35,35,36,40,45,46,52,70])
bins = [data4[i:i+9] for i in range(0, 27, 9)]
print("\\nPRACTICAL 4 - BINNING")
for i, b in enumerate(bins, 1):
    mean = b.mean()
    median = np.median(b)
    boundaries = np.array([b[0] if abs(x-b[0]) <= abs(x-b[-1]) else b[-1] for x in b])
    print(f"Bin {i}: {b.tolist()} | mean={mean:.2f} | median={median:.2f}")
    print("  Smoothed by mean:  ", [round(mean, 2)] * len(b))
    print("  Smoothed by median:", [median] * len(b))
    print("  Bin boundaries:    ", boundaries.tolist())

# Practical 5: Linear regression demonstration using Iris features.
# Target: petal length; predictor: petal width. This is a demonstration dataset
# because the practical sheet does not supply a separate regression dataset.
iris = load_iris(as_frame=True)
X = iris.data[["petal width (cm)"]]
y = iris.data["petal length (cm)"]
model = LinearRegression().fit(X, y)
pred = model.predict(X)
print("\\nPRACTICAL 5 - LINEAR REGRESSION (Iris demonstration)")
print(f"Equation: petal_length = {model.intercept_:.4f} + {model.coef_[0]:.4f} * petal_width")
print(f"R2={r2_score(y, pred):.4f}, MSE={mean_squared_error(y, pred):.4f}")
plt.scatter(X.iloc[:,0], y, label="Actual")
order = np.argsort(X.iloc[:,0].values)
plt.plot(X.iloc[order,0], pred[order], label="Regression line")
plt.xlabel("Petal width (cm)"); plt.ylabel("Petal length (cm)")
plt.title("Practical 5: Linear Regression"); plt.legend(); plt.tight_layout()
plt.savefig("practical5_regression.png", dpi=150); plt.close()

# Practical 8: K-means on standardized Iris data
X_iris = iris.data
scaler = StandardScaler()
Xs = scaler.fit_transform(X_iris)
km = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_km = km.fit_predict(Xs)
print("\\nPRACTICAL 8 - K-MEANS")
print("Cluster sizes:", pd.Series(labels_km).value_counts().sort_index().to_dict())
print("Silhouette score:", round(silhouette_score(Xs, labels_km), 4))
plt.scatter(Xs[:,0], Xs[:,1], c=labels_km)
plt.xlabel("Standardized sepal length"); plt.ylabel("Standardized sepal width")
plt.title("Practical 8: K-means clusters"); plt.tight_layout()
plt.savefig("practical8_kmeans.png", dpi=150); plt.close()

# Practical 9: K-medoids (PAM) - requires scikit-learn-extra
try:
    pam = KMedoids(n_clusters=3, random_state=42, method="pam")
    labels_pam = pam.fit_predict(Xs)
    print("\\nPRACTICAL 9 - K-MEDOIDS (PAM)")
    print("Cluster sizes:", pd.Series(labels_pam).value_counts().sort_index().to_dict())
    print("Medoid row indices:", pam.medoid_indices_.tolist())
    print("Silhouette score:", round(silhouette_score(Xs, labels_pam), 4))
    plt.scatter(Xs[:,0], Xs[:,1], c=labels_pam)
    plt.scatter(Xs[pam.medoid_indices_,0], Xs[pam.medoid_indices_,1], marker="X", s=180)
    plt.xlabel("Standardized sepal length"); plt.ylabel("Standardized sepal width")
    plt.title("Practical 9: K-medoids (PAM)"); plt.tight_layout()
    plt.savefig("practical9_kmedoids.png", dpi=150); plt.close()
except ImportError:
    print("\\nPRACTICAL 9: Install optional dependency with: pip install scikit-learn-extra")

# Practical 10: Agglomerative hierarchical clustering on Iris
hier = AgglomerativeClustering(n_clusters=3, linkage="ward")
labels_h = hier.fit_predict(Xs)
print("\\nPRACTICAL 10 - HIERARCHICAL CLUSTERING")
print("Cluster sizes:", pd.Series(labels_h).value_counts().sort_index().to_dict())
print("Silhouette score:", round(silhouette_score(Xs, labels_h), 4))
plt.scatter(Xs[:,0], Xs[:,1], c=labels_h)
plt.xlabel("Standardized sepal length"); plt.ylabel("Standardized sepal width")
plt.title("Practical 10: Hierarchical clusters"); plt.tight_layout()
plt.savefig("practical10_hierarchical.png", dpi=150); plt.close()
