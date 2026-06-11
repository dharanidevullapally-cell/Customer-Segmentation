import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv("data/Mall_Customers.csv")

X = df[['Annual Income (k$)',
        'Spending Score (1-100)']]

kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

df['Cluster'] = kmeans.fit_predict(X)
df.to_csv("outputs/customer_segments.csv", index=False)

print("customer_segments.csv saved successfully!")

plt.figure(figsize=(10,6))

plt.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=df['Cluster']
)

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=300,
    marker='X'
)

plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")

plt.savefig("outputs/customer_segments.png")

df.to_csv("outputs/customer_segments.csv", index=False)

print("Files saved successfully!")