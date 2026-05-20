

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

df1 = pd.read_csv("/content/sample_data/data.csv")
df=df1.copy()
df.head()

df.info()

df.describe()

df.drop(columns=["id","Unnamed: 32"],inplace=True)

df.head()

df.isna().sum()

df["diagnosis"] = df["diagnosis"].map({"M": 1,"B": 0})

df["diagnosis"].value_counts()

grouped = df.groupby("diagnosis").mean()
grouped

df.groupby("diagnosis")[["radius_mean","texture_mean","area_mean"]].mean()

mean_features = df[["diagnosis", "radius_mean", "texture_mean"]]
worst_features = df[["diagnosis", "radius_worst", "texture_worst"]]

merged_df = pd.merge(
    mean_features,
    worst_features,
    on="diagnosis",
    how="inner"
)
merged_df.head()

"""#Feature Scaling"""

X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_scaled.shape

sns.countplot(x=y)
plt.title("Diagnosis Distribution")
plt.show()

plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()

df = pd.DataFrame(X_scaled, columns=X.columns)
df["diagnosis"] = y.values

df.head()

"""#Scaling"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

"""#k_meens"""

inertias = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_train_scaled)
    inertias.append(km.inertia_)

plt.figure()
plt.plot(list(K_range), inertias, marker='o')
plt.xlabel("k (عدد الكلاستر)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

sil_scores = []
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_train_scaled)
    sil = silhouette_score(X_train_scaled, labels)
    sil_scores.append(sil)

plt.figure()
plt.plot(list(K_range), sil_scores, marker='o')
plt.xlabel("k (عدد الكلاستر)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores")
plt.show()

best_k = list(K_range)[int(np.argmax(sil_scores))]
best_k, max(sil_scores)

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
train_clusters = kmeans.fit_predict(X_train_scaled)
test_clusters  = kmeans.predict(X_test_scaled)

pca = PCA(n_components=2, random_state=42)
X_train_2d = pca.fit_transform(X_train_scaled)
X_test_2d  = pca.transform(X_test_scaled)

plt.figure()
plt.scatter(X_train_2d[:,0], X_train_2d[:,1], c=train_clusters)
plt.title(f"KMeans Clusters (Train) with k={best_k} (PCA 2D)")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.show()

cluster_analysis = pd.DataFrame({
    "diagnosis": y_train.values,
    "cluster": train_clusters
})

print("Cluster vs Diagnosis (counts):")
print(pd.crosstab(cluster_analysis["cluster"], cluster_analysis["diagnosis"]))

print("\nCluster vs Diagnosis (row %):")
print(pd.crosstab(cluster_analysis["cluster"], cluster_analysis["diagnosis"], normalize='index') * 100)

train_df_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
train_df_scaled["cluster"] = train_clusters
cluster_profile = train_df_scaled.groupby("cluster").mean()

cluster_profile.head()

X_train_aug = X_train.copy()
X_test_aug = X_test.copy()

X_train_aug["cluster"] = train_clusters
X_test_aug["cluster"]  = test_clusters

scaler2 = StandardScaler()
X_train_aug_scaled = scaler2.fit_transform(X_train_aug)
X_test_aug_scaled  = scaler2.transform(X_test_aug)

"""#KNN"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_aug_scaled, y_train)

y_pred_knn = knn.predict(X_test_aug_scaled)

print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))
print("\nClassification Report:\n", classification_report(y_test, y_pred_knn))

cm_knn = confusion_matrix(y_test, y_pred_knn)

plt.figure()
plt.imshow(cm_knn)
plt.title("KNN Confusion Matrix")
plt.colorbar()

classes = ["Benign", "Malignant"]
plt.xticks(np.arange(len(classes)), classes)
plt.yticks(np.arange(len(classes)), classes)

for i in range(cm_knn.shape[0]):
    for j in range(cm_knn.shape[1]):
        plt.text(j, i, cm_knn[i, j],
                 ha="center", va="center")

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

"""#SVM"""

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

svm = SVC(kernel="rbf", random_state=42)
svm.fit(X_train_aug_scaled, y_train)

y_pred_svm = svm.predict(X_test_aug_scaled)

print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))
print("\nClassification Report:\n", classification_report(y_test, y_pred_svm))

cm_svm = confusion_matrix(y_test, y_pred_svm)

plt.figure()
plt.imshow(cm_svm)
plt.title("SVM Confusion Matrix")
plt.colorbar()

plt.xticks(np.arange(len(classes)), classes)
plt.yticks(np.arange(len(classes)), classes)

for i in range(cm_svm.shape[0]):
    for j in range(cm_svm.shape[1]):
        plt.text(j, i, cm_svm[i, j],
                 ha="center", va="center")

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

