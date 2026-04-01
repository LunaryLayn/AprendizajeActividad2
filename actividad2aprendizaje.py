import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from sklearn.tree import plot_tree
import matplotlib.pyplot as plt


output_dir = "./salida_graficas"
os.makedirs(output_dir, exist_ok=True)


df = pd.read_csv("./datos.csv")

corr = df.corr(numeric_only=True)


df = df.dropna(subset=["CO"])

df["CO_clase"] = pd.qcut(
    df["CO"],
    q=3,
    labels=["Bajo","Medio","Alto"]
)


features = ["SO2","NO","NO2","PM2.5","PM10","NOx","O3"]

X = df[features]
y = df["CO_clase"]


X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)


parametros = {
    "max_depth":[3,5,10,None],
    "min_samples_split":[2,5,10],
    "criterion":["gini","entropy"]
}

grid = GridSearchCV(
    DecisionTreeClassifier(),
    parametros,
    cv=5,
    scoring="accuracy"
)

grid.fit(X_train, y_train)

modelo = grid.best_estimator_

pred_test = modelo.predict(X_test)

print("\n==============================")
print("MODELO CON NOx")
print("==============================")

print("\nAccuracy:")
print(accuracy_score(y_test, pred_test))

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, pred_test))

print("\nClassification report:")
print(classification_report(y_test, pred_test))

print("\nMejores parámetros encontrados:")
print(grid.best_params_)

print("\nMejor score validación cruzada:")
print(grid.best_score_)


plt.figure(figsize=(40,25))

plot_tree(
    modelo,
    feature_names=features,
    class_names=["Bajo","Medio","Alto"],
    filled=True,
    fontsize=9
)

plt.savefig(f"{output_dir}/arbol_CO_con_NOx.png", dpi=300)
plt.close()


features_sin = ["SO2","NO","NO2","PM2.5","PM10","O3"]

X2 = df[features_sin]

X_temp2, X_test2, y_temp2, y_test2 = train_test_split(
    X2,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train2, X_val2, y_train2, y_val2 = train_test_split(
    X_temp2,
    y_temp2,
    test_size=0.25,
    random_state=42,
    stratify=y_temp2
)

grid2 = GridSearchCV(
    DecisionTreeClassifier(),
    parametros,
    cv=5,
    scoring="accuracy"
)

grid2.fit(X_train2, y_train2)

modelo2 = grid2.best_estimator_

pred2 = modelo2.predict(X_test2)

acc2 = accuracy_score(y_test2, pred2)

print("\n==============================")
print("MODELO SIN NOx")
print("==============================")

print("\nAccuracy:")
print(acc2)

print("\nMatriz de confusión:")
print(confusion_matrix(y_test2, pred2))

print("\nClassification report:")
print(classification_report(y_test2, pred2))

print("\nMejores parámetros encontrados:")
print(grid2.best_params_)

print("\nMejor score validación cruzada:")
print(grid2.best_score_)


plt.figure(figsize=(40,25))

plot_tree(
    modelo2,
    feature_names=features_sin,
    class_names=["Bajo","Medio","Alto"],
    filled=True,
    fontsize=9
)

plt.savefig(f"{output_dir}/arbol_CO_sin_NOx.png", dpi=300)
plt.close()


pred1 = modelo.predict(X_test)
acc1 = accuracy_score(y_test, pred1)

print("\n==============================")
print("COMPARACIÓN FINAL")
print("==============================")

print("Accuracy con NOx :", acc1)
print("Accuracy sin NOx :", acc2)
print("Diferencia :", acc1 - acc2)