# Importación de librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score
from matplotlib.colors import ListedColormap

# Cargar el conjunto de datos 'Social_Network_Ads.csv'
dataset = pd.read_csv('Social_Network_Ads.csv')

# Separa las características (X) y la variable objetivo (y)
X = dataset.iloc[:, :-1].values  # Todas las columnas menos la última
y = dataset.iloc[:, -1].values   # Última columna es la variable objetivo

# Dividir los datos en conjuntos de entrenamiento (75%) y prueba (25%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Normalizar las características para mejorar el rendimiento del SVM
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # Ajusta y transforma los datos de entrenamiento
X_test = scaler.transform(X_test)        # Solo transforma los datos de prueba

# Entrenar el clasificador SVM con kernel RBF (Radial Basis Function)
classifier = SVC(kernel='rbf', random_state=0)
classifier.fit(X_train, y_train)

# Hacer predicciones con el conjunto de prueba
y_pred = classifier.predict(X_test)

# Evaluar el rendimiento del modelo con una matriz de confusión y precisión
cm = confusion_matrix(y_test, y_pred)  # Matriz de confusión
print("Matriz de confusión:")
print(cm)
print("Precisión:", accuracy_score(y_test, y_pred))  # Precisión del modelo

# Aplicar k-Fold Cross Validation (con 10 pliegues) para validar el modelo
accuracies = cross_val_score(estimator=classifier, X=X_train, y=y_train, cv=10)
print("\nPrecisión media de k-Fold Cross Validation: {:.2f} %".format(accuracies.mean() * 100))
print("Desviación estándar: {:.2f} %".format(accuracies.std() * 100))

# Función para visualizar los resultados de la clasificación
def plot_decision_boundary(X_set, y_set, classifier, title, xlabel, ylabel):
    # Crear una malla para graficar las fronteras de decisión
    X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                         np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))
    plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
                 alpha=0.75, cmap=ListedColormap(('red', 'green')))  # Colores para las clases

    # Establecer límites de los ejes
    plt.xlim(X1.min(), X1.max())
    plt.ylim(X2.min(), X2.max())

    # Graficar los puntos de datos, coloreados según la clase
    for i, j in enumerate(np.unique(y_set)):
        plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                    c=ListedColormap(('red', 'green'))(i), label=j)

    # Agregar título y etiquetas
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.show()

# Visualizar los resultados en el conjunto de entrenamiento
plot_decision_boundary(X_train, y_train, classifier, 'SVM con Kernel RBF (Conjunto de Entrenamiento)', 'Edad', 'Salario Estimado')

# Visualizar los resultados en el conjunto de prueba
plot_decision_boundary(X_test, y_test, classifier, 'SVM con Kernel RBF (Conjunto de Prueba)', 'Edad', 'Salario Estimado')
