# =====================================================
# EJEMPLO 59: Predicción de TIEMPO DE UN VIAJE a partir de DISTANCIA
# Aprendizaje Supervisado - Regresión Lineal
# Alumno: Zavala Medina | NC: 0150
# =====================================================

# 1. IMPORTAR LIBRERÍAS
print("1. Importando librerías...")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS (simulamos 25 viajes)
print("\n2. Creando los datos...")
np.random.seed(59)
distancias = np.random.uniform(20, 500, 25)

tiempos = 0.2 + 0.0125 * distancias + np.random.normal(0, 0.25, 25)

datos = pd.DataFrame({
    'Distancia_km': distancias,
    'Tiempo_viaje_hrs': tiempos
})

print("Primeros 5 datos:")
print(datos.head())

# 3. SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
print("\n3. Separando en entrenamiento y prueba...")
X = datos[['Distancia_km']]
y = datos['Tiempo_viaje_hrs']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=59
)

# 4. ENTRENAR EL MODELO
print("\n4. Entrenando el modelo...")
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. HACER PREDICCIONES
print("\n5. Haciendo predicciones...")
predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO
print("\n6. Evaluando el modelo...")
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"Error cuadrático medio (MSE): {mse:.2f}")
print(f"R2 (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"Fórmula aprendida: Tiempo = {modelo.intercept_:.2f} + {modelo.coef_[0]:.4f} * Distancia")

# 7. PREDECIR UN CASO NUEVO
print("\n7. Prediciendo un caso nuevo...")
nueva_distancia = np.array([[250.0]])
tiempo_predicho = modelo.predict(nueva_distancia)
print(f"Para una distancia de 250.0 km, el tiempo predicho es: {tiempo_predicho[0]:.2f} hrs")

# 8. VISUALIZAR RESULTADOS
print("\n8. Visualizando resultados...")
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

sns.scatterplot(x=X_train['Distancia_km'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Distancia_km'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

x_linea = np.linspace(20, 500, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

plt.scatter(250.0, tiempo_predicho, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('Predicción de Tiempo de un Viaje a partir de Distancia', fontsize=14, fontweight='bold')
plt.xlabel('Distancia (km)')
plt.ylabel('Tiempo de viaje (hrs)')
plt.legend()
plt.tight_layout()
plt.show()

print("Zavala Medina | NC= 0150")