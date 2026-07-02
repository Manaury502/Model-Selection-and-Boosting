# Grid Search

# Importación de librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Cargar el conjunto de datos 'Social_Network_Ads.csv'
dataset = pd.read_csv('Social_Network_Ads.csv')
X = dataset.iloc[:, :-1].values  # Las características (todas las columnas menos la última)
y = dataset.iloc[:, -1].values   # La variable objetivo (última columna)

# Dividir el conjunto de datos en conjunto de entrenamiento y conjunto de prueba
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)

# Normalización de las características para mejorar el rendimiento del modelo
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)  # Ajusta y transforma el conjunto de entrenamiento
X_test = sc.transform(X_test)        # Solo transforma el conjunto de prueba

# Entrenar el clasificador SVM con kernel RBF (función de base radial)
from sklearn.svm import SVC
classifier = SVC(kernel = 'rbf', random_state = 0)
classifier.fit(X_train, y_train)

# Generar la matriz de confusión y evaluar el modelo
from sklearn.metrics import confusion_matrix, accuracy_score
y_pred = classifier.predict(X_test)  # Hacer predicciones con el conjunto de prueba
cm = confusion_matrix(y_test, y_pred)  # Matriz de confusión
print(cm)
accuracy_score(y_test, y_pred)  # Precisión del modelo

# Aplicar validación cruzada k-Fold con 10 pliegues para evaluar el rendimiento del modelo
from sklearn.model_selection import cross_val_score
accuracies = cross_val_score(estimator = classifier, X = X_train, y = y_train, cv = 10)  # 10 pliegues
print("Precisión media: {:.2f} %".format(accuracies.mean()*100))  # Media de la precisión
print("Desviación estándar: {:.2f} %".format(accuracies.std()*100))  # Desviación estándar

# Aplicar Grid Search para encontrar los mejores parámetros y el mejor modelo
from sklearn.model_selection import GridSearchCV

# Definir los parámetros a evaluar en el Grid Search
parameters = [{'C': [0.25, 0.5, 0.75, 1], 'kernel': ['linear']},  # Evaluar valores de C y kernel lineal
              {'C': [0.25, 0.5, 0.75, 1], 'kernel': ['rbf'], 'gamma': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}]  # Evaluar valores de C y gamma para kernel RBF

# Crear el Grid Search y ajustarlo a los datos de entrenamiento
grid_search = GridSearchCV(estimator = classifier,
                           param_grid = parameters,
                           scoring = 'accuracy',
                           cv = 10,  # 10 pliegues de validación cruzada
                           n_jobs = -1)  # Usar todos los núcleos disponibles
grid_search.fit(X_train, y_train)

# Obtener el mejor modelo y los mejores parámetros
best_accuracy = grid_search.best_score_  # Mejor precisión obtenida
best_parameters = grid_search.best_params_  # Mejores parámetros encontrados
print("Mejor Precisión: {:.2f} %".format(best_accuracy*100))  # Mostrar la mejor precisión
print("Mejores Parámetros:", best_parameters)  # Mostrar los mejores parámetros

# Visualización de los resultados para el conjunto de entrenamiento
from matplotlib.colors import ListedColormap
X_set, y_set = X_train, y_train

# Crear una malla para graficar las fronteras de decisión
X1, X2 = np.meshgrid(np.arange(start = X_set[:, 0].min() - 1, stop = X_set[:, 0].max() + 1, step = 0.01),
                     np.arange(start = X_set[:, 1].min() - 1, stop = X_set[:, 1].max() + 1, step = 0.01))

# Graficar las fronteras de decisión
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha = 0.75, cmap = ListedColormap(('red', 'green')))
plt.xlim(X1.min(), X1.max())  # Establecer los límites de los ejes
plt.ylim(X2.min(), X2.max())

# Graficar los puntos de datos
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = ListedColormap(('red', 'green'))(i), label = j)
plt.title('SVM con Kernel RBF (Conjunto de Entrenamiento)')
plt.xlabel('Edad')  # Etiqueta para el eje X
plt.ylabel('Salario Estimado')  # Etiqueta para el eje Y
plt.legend()
plt.show()

# Visualización de los resultados para el conjunto de prueba
X_set, y_set = X_test, y_test

# Crear una malla para graficar las fronteras de decisión
X1, X2 = np.meshgrid(np.arange(start = X_set[:, 0].min() - 1, stop = X_set[:, 0].max() + 1, step = 0.01),
                     np.arange(start = X_set[:, 1].min() - 1, stop = X_set[:, 1].max() + 1, step = 0.01))

# Graficar las fronteras de decisión
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha = 0.75, cmap = ListedColormap(('red', 'green')))
plt.xlim(X1.min(), X1.max())  # Establecer los límites de los ejes
plt.ylim(X2.min(), X2.max())

# Graficar los puntos de datos
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = ListedColormap(('red', 'green'))(i), label = j)
plt.title('SVM con Kernel RBF (Conjunto de Prueba)')
plt.xlabel('Edad')  # Etiqueta para el eje X
plt.ylabel('Salario Estimado')  # Etiqueta para el eje Y
plt.legend()
plt.show()
