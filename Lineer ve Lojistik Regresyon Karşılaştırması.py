# Senaryo
# Bir öğrencinin çalışma süresi (saat) ile:
# aldığı not arasındaki ilişki (Lineer Regresyon)
# geçti / kaldı durumu (Lojistik Regresyon)
# incelenecek.
# Veri Seti (20 adet)
# hours = [1,2,2.5,3,3.5,4,4.5,5,5.5,6,
# 6.5,7,7.5,8,8.5,9,9.5,10,10.5,11]
# scores = [15,18,25,30,35,40,45,50,55,60,
# 65,70,72,78,82,85,88,92,95,98]
# # 50 üstü geçen kabul ediliyor
# passed = [0,0,0,0,0,0,0,1,1,1,
# 1,1,1,1,1,1,1,1,1,1]


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

hours = [1,2,2.5,3,3.5,4,4.5,5,5.5,6,
6.5,7,7.5,8,8.5,9,9.5,10,10.5,11]
scores = [15,18,25,30,35,40,45,50,55,60,
65,70,72,78,82,85,88,92,95,98]
passed = [0,0,0,0,0,0,0,1,1,1,
1,1,1,1,1,1,1,1,1,1]

df=pd.DataFrame({
    "Hours":hours,
    "Scores":scores
})
X=df[["Hours"]]
y=df["Scores"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
print(X_train)
print(X_test)

lineer=LinearRegression()
model=lineer.fit(X_train,y_train)
print(model)

y_pred=model.predict(X_test)
print(y_pred)


mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print(f"mean_absolute_error: {mae}")
print(f"mean_squared_error: {mse}")
print(f"r2: {r2}")
print(f"Katsayı: {model.coef_}")
print(f"intercept: {model.intercept_}")


print(plt.scatter(y_test,y_pred))
plt.show()

print(sns.regplot(x=df["Hours"],y=df["Scores"]))
print(plt.title("Çalışma Saati → Not Tahmini"))
print(plt.xlabel("Hours"))
print(plt.ylabel("Scores"))
plt.show()



################################### Lojistik Regresyon ###################################


df1=pd.DataFrame({
    "Hours":hours,
    "Passed":passed
})

X_lojistik=df1[["Hours"]]
y_lojistik=df1["Passed"]

X_lojistik_train,X_lojistik_test,y_lojistik_train,y_lojistik_test=train_test_split(X_lojistik,y_lojistik,test_size=0.20,random_state=42)

scaler1=StandardScaler()
X_lojistik_train=scaler1.fit_transform(X_lojistik_train)
X_lojistik_test=scaler1.transform(X_lojistik_test)
print(X_lojistik_train)
print(X_lojistik_test)

logistic1=LogisticRegression()
model1=logistic1.fit(X_lojistik_train,y_lojistik_train)
print(model1)

y_logistk_pred=logistic1.predict(X_lojistik_test)
print(y_logistk_pred)

from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

print(accuracy_score(y_lojistik_test,y_logistk_pred))
print(classification_report(y_lojistik_test,y_logistk_pred))
print(confusion_matrix(y_lojistik_test,y_logistk_pred))

print(sns.regplot(x=df1["Hours"],y=df1["Passed"]))
print(plt.title("Çalışma Saati →  Geçti/Kaldı tahmini"))
print(plt.xlabel("Hours"))
print(plt.ylabel("PAssed"))
plt.show()





























