# XGBoost - Modelo de Clasificación

# Importación de las librerías necesarias
import numpy as np   # Librería para operaciones numéricas
import matplotlib.pyplot as plt  # Librería para gráficos
import pandas as pd  # Librería para manipulación de datos

# Carga del dataset (conjunto de datos)
dataset = pd.read_csv('Data.csv')  # Cargar el archivo CSV
X = dataset.iloc[:, :-1].values  # Seleccionar todas las columnas menos la última (características)
y = dataset.iloc[:, -1].values   # Seleccionar la última columna (etiquetas/clases)

# Dividir el conjunto de datos en un conjunto de entrenamiento y un conjunto de prueba
from sklearn.model_selection import train_test_split
# El 80% de los datos se usan para entrenamiento, y el 20% para prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

# Entrenamiento del modelo XGBoost sobre el conjunto de entrenamiento
from xgboost import XGBClassifier
# Crear el clasificador XGBoost
classifier = XGBClassifier()
# Entrenar el modelo con los datos de entrenamiento
classifier.fit(X_train, y_train)

# Evaluación del modelo usando la matriz de confusión y la precisión
from sklearn.metrics import confusion_matrix, accuracy_score
# Realizar predicciones sobre el conjunto de prueba
y_pred = classifier.predict(X_test)
# Crear la matriz de confusión para evaluar el rendimiento del modelo
cm = confusion_matrix(y_test, y_pred)
print(cm)  # Imprimir la matriz de confusión
# Calcular y mostrar la precisión del modelo
accuracy = accuracy_score(y_test, y_pred)
print(f"Precisión: {accuracy * 100:.2f}%")

# Aplicación de la validación cruzada con k-Fold para obtener una evaluación más robusta
from sklearn.model_selection import cross_val_score
# Realizar validación cruzada con 10 pliegues (k=10)
accuracies = cross_val_score(estimator = classifier, X = X_train, y = y_train, cv = 10)
# Mostrar la precisión media y la desviación estándar obtenida de la validación cruzada
print(f"Precisión media de la validación cruzada: {accuracies.mean() * 100:.2f}%")
print(f"Desviación estándar: {accuracies.std() * 100:.2f}%")
