import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

st.title("Ejemplo de Aprendizaje No Supervisado - K-Means")

st.write("Esta aplicación muestra cómo funciona el algoritmo K-Means para agrupar datos.")

# Selección de número de clusters
k = st.slider("Selecciona el número de clusters", 2, 10, 3)

# Generar datos de ejemplo
X, y = make_blobs(n_samples=300, centers=4, random_state=42)

# Aplicar K-Means
modelo = KMeans(n_clusters=k)
modelo.fit(X)

labels = modelo.predict(X)
centroides = modelo.cluster_centers_

# Convertir a DataFrame
df = pd.DataFrame(X, columns=["X1", "X2"])
df["Cluster"] = labels

st.write("Datos agrupados:")
st.dataframe(df)

# Graficar resultados
fig, ax = plt.subplots()

ax.scatter(X[:,0], X[:,1], c=labels)
ax.scatter(centroides[:,0], centroides[:,1], marker="X", s=200)

ax.set_title("Clusters generados por K-Means")

st.pyplot(fig)