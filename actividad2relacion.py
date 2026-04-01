import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("./datos.csv")

corr = df.corr(numeric_only=True)

print("Matriz completa de correlaciones:")
print(corr)

print("\nCorrelación CO con el resto:")
print(corr["CO"].sort_values(ascending=False))

print("\nCorrelación NOx con el resto:")
print(corr["NOx"].sort_values(ascending=False))

print("\nObservamos correlación fuerte positiva entre CO y NOx")


df = df.dropna(subset=["CO"])

df["CO_clase"] = pd.qcut(
    df["CO"],
    q=3,
    labels=["Bajo","Medio","Alto"]
)

print("\n==============================")
print("DISCRETIZACIÓN DE CO")
print("==============================")
print(df["CO_clase"].value_counts())


features = ["SO2","NO","NO2","PM2.5","PM10","NOx","O3"]

X = df[features]
y = df["CO_clase"]

print("\n==============================")
print("VARIABLES PREDICTORAS")
print("==============================")
print(features)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

modelo1 = DecisionTreeClassifier()

modelo1.fit(X_train, y_train)

pred1 = modelo1.predict(X_test)

acc1 = accuracy_score(y_test, pred1)

print("\n==============================")
print("MODELO CON TODAS LAS VARIABLES")
print("==============================")
print("Accuracy:", acc1)


features_sin = ["SO2","NO2","PM2.5","PM10","NO","O3"]

X2 = df[features_sin]

print("\n==============================")
print("QUITANDO VARIABLE MAS CORRELACIONADA (NOx)")
print("==============================")
print("Nuevas variables:")
print(features_sin)


X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

modelo2 = DecisionTreeClassifier()

modelo2.fit(X_train2, y_train2)

pred2 = modelo2.predict(X_test2)

acc2 = accuracy_score(y_test2, pred2)

print("\n==============================")
print("MODELO SIN NOx")
print("==============================")
print("Accuracy:", acc2)


print("\n==============================")
print("COMPARACIÓN FINAL")
print("==============================")

print("Accuracy con NOx :", acc1)
print("Accuracy sin NOx :", acc2)
print("Diferencia :", acc1 - acc2)