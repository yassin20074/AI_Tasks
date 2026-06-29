import pandas as pd

from sklearn.cluster import KMeans

from sklearn.cluster import DBSCAN

from sklearn.cluster import AgglomerativeClustering

from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/cleaned_data.csv")

df = pd.get_dummies(df)

scaler = StandardScaler()

X = scaler.fit_transform(df)

 
# KMeans
 

kmeans = KMeans(

    n_clusters=3,

    random_state=42

)

labels = kmeans.fit_predict(X)

print("KMeans")

print(labels)
 
# DBSCAN
 

dbscan = DBSCAN(

    eps=0.5,

    min_samples=5

)

labels = dbscan.fit_predict(X)

print("DBSCAN")

print(labels)

 
# Hierarchical
 
hierarchical = AgglomerativeClustering(

    n_clusters=3

)

labels = hierarchical.fit_predict(X)

print("Hierarchical")

print(labels)