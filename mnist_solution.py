"""
=============================================================
  TecnoForms - Clasificación de Dígitos Manuscritos
  Integrantes:
  GRANADOS CULLI, WILLIAM
  FARFAN PENAGOS, CYNTHIA
 
=============================================================
  Algoritmos implementados:
    1. CNN (Convolutional Neural Network) - Modelo principal
    2. KNN (K-Nearest Neighbors)          - Comparación
    3. SVM (Support Vector Machine)       - Comparación
    4. K-Means                            - Análisis no supervisado
=============================================================
"""

# ── 1. IMPORTACIONES ─────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Machine Learning clásico
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.model_selection import cross_val_score

print("=" * 60)
print("  TecnoForms - Clasificación de Dígitos Manuscritos")
print("=" * 60)
print(f"  TensorFlow: {tf.__version__}")
print(f"  Keras:      {tf.__version__}")
print("=" * 60)


# ── 2. CARGA Y PREPROCESAMIENTO DE DATOS ─────────────────────
print("\n[1/5] Cargando dataset MNIST...")
(X_train_raw, y_train), (X_test_raw, y_test) = keras.datasets.mnist.load_data()

# Información del dataset
print(f"  Train: {X_train_raw.shape}  |  Test: {X_test_raw.shape}")
print(f"  Clases: {np.unique(y_train)} (dígitos 0-9)")

def preprocesar_imagenes(X_train, X_test):
    """
    Pipeline de preprocesamiento:
      1. Normalización [0, 255] → [0.0, 1.0]
      2. Reshape para CNN (añade canal de color: 28×28×1)
    """
    # Normalización: mejora convergencia y estabilidad numérica
    X_train_norm = X_train.astype('float32') / 255.0
    X_test_norm  = X_test.astype('float32')  / 255.0

    # Reshape para CNN: (N, 28, 28) → (N, 28, 28, 1)
    X_train_cnn = X_train_norm.reshape(-1, 28, 28, 1)
    X_test_cnn  = X_test_norm.reshape(-1, 28, 28, 1)

    return X_train_norm, X_test_norm, X_train_cnn, X_test_cnn

X_train_flat, X_test_flat, X_train_cnn, X_test_cnn = preprocesar_imagenes(
    X_train_raw, X_test_raw
)

# One-hot encoding para CNN
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_test_oh  = keras.utils.to_categorical(y_test,  10)

print(f"  Preprocesamiento: OK | Forma CNN: {X_train_cnn.shape}")


# ── 3. VISUALIZACIÓN DE MUESTRAS ─────────────────────────────
def visualizar_muestras(X, y, titulo="Muestras del dataset MNIST"):
    fig, axes = plt.subplots(2, 10, figsize=(16, 4))
    fig.suptitle(titulo, fontsize=14, fontweight='bold', y=1.02)
    for digito in range(10):
        idx = np.where(y == digito)[0][0]
        axes[0, digito].imshow(X[idx], cmap='gray')
        axes[0, digito].set_title(f'Dígito {digito}', fontsize=9)
        axes[0, digito].axis('off')
        # Segunda fila: otra muestra aleatoria
        idx2 = np.where(y == digito)[0][3]
        axes[1, digito].imshow(X[idx2], cmap='gray')
        axes[1, digito].axis('off')
    plt.tight_layout()
    plt.savefig('01_muestras_dataset.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Guardado: 01_muestras_dataset.png")

visualizar_muestras(X_train_raw, y_train, "Muestras MNIST - TecnoForms")


# ── 4. ARQUITECTURA CNN ───────────────────────────────────────
print("\n[2/5] Construyendo red neuronal convolucional (CNN)...")

def construir_cnn():
    """
    Arquitectura CNN para reconocimiento de dígitos manuscritos.
    
    Analogía: Es como un detective que primero busca bordes y curvas
    simples (Conv1), luego combina esas pistas para detectar formas
    más complejas (Conv2), y finalmente toma la decisión final (Dense).
    
    Capas:
      Conv2D(32)  → Detecta 32 patrones básicos (bordes, líneas)
      Conv2D(64)  → Detecta 64 patrones complejos (curvas, esquinas)
      MaxPool     → Reduce dimensionalidad, mantiene features importantes
      Dropout     → Regularización: previene overfitting
      Dense(128)  → Combina todo y aprende relaciones de alto nivel
      Dense(10)   → Salida: probabilidad para cada dígito (0-9)
    """
    modelo = keras.Sequential([
        # Bloque 1: Extracción de features básicas
        layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                      input_shape=(28, 28, 1), name='conv1'),
        layers.BatchNormalization(name='bn1'),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        layers.Dropout(0.25, name='drop1'),

        # Bloque 2: Extracción de features complejas
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv3'),
        layers.BatchNormalization(name='bn2'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv4'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        layers.Dropout(0.25, name='drop2'),

        # Bloque 3: Clasificación
        layers.Flatten(name='flatten'),
        layers.Dense(128, activation='relu', name='dense1'),
        layers.BatchNormalization(name='bn3'),
        layers.Dropout(0.5, name='drop3'),
        layers.Dense(10, activation='softmax', name='salida')
    ], name='CNN_TecnoForms')

    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return modelo

modelo_cnn = construir_cnn()
modelo_cnn.summary()

# Conteo de parámetros
params = modelo_cnn.count_params()
print(f"\n  Total parámetros: {params:,}")


# ── 5. ENTRENAMIENTO CNN ──────────────────────────────────────
print("\n[3/5] Entrenando CNN...")

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=5,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=3, min_lr=1e-7, verbose=1)
]

# Data augmentation en tiempo real
datagen = keras.preprocessing.image.ImageDataGenerator(
    rotation_range=10,       # Rotación hasta 10°
    width_shift_range=0.1,   # Desplazamiento horizontal
    height_shift_range=0.1,  # Desplazamiento vertical
    zoom_range=0.1           # Zoom ligero
)
datagen.fit(X_train_cnn)

# Separar validación manualmente antes del datagen
split = int(len(X_train_cnn) * 0.9)
X_tr, X_val = X_train_cnn[:split], X_train_cnn[split:]
y_tr, y_val = y_train_oh[:split],  y_train_oh[split:]

historia = modelo_cnn.fit(
    datagen.flow(X_tr, y_tr, batch_size=128),
    epochs=20,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)


# Evaluación final CNN
loss_test, acc_test = modelo_cnn.evaluate(X_test_cnn, y_test_oh, verbose=0)
print(f"\n  CNN → Accuracy en test: {acc_test:.4f} ({acc_test*100:.2f}%)")


# ── 6. MODELOS COMPARATIVOS ───────────────────────────────────
print("\n[4/5] Entrenando modelos comparativos (submuestra)...")

# Usamos submuestra para KNN y SVM (son lentos con 60k muestras)
N_TRAIN, N_TEST = 10000, 2000
X_tr = X_train_flat[:N_TRAIN].reshape(N_TRAIN, -1)
X_te = X_test_flat[:N_TEST].reshape(N_TEST, -1)
y_tr = y_train[:N_TRAIN]
y_te = y_test[:N_TEST]

# Escalado para SVM
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc = scaler.transform(X_te)

# ── KNN ────────────────────────────────────────────────────
print("  Entrenando KNN (k=5)...")
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
knn.fit(X_tr, y_tr)
y_pred_knn = knn.predict(X_te)
acc_knn = accuracy_score(y_te, y_pred_knn)
print(f"  KNN Accuracy: {acc_knn:.4f} ({acc_knn*100:.2f}%)")

# ── SVM ────────────────────────────────────────────────────
print("  Entrenando SVM (RBF kernel)...")
svm = SVC(kernel='rbf', C=5, gamma='scale', decision_function_shape='ovr')
svm.fit(X_tr_sc, y_tr)
y_pred_svm = svm.predict(X_te_sc)
acc_svm = accuracy_score(y_te, y_pred_svm)
print(f"  SVM Accuracy: {acc_svm:.4f} ({acc_svm*100:.2f}%)")

# ── K-Means (análisis de clustering) ──────────────────────
print("  Ejecutando K-Means (k=10)...")
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
kmeans.fit(X_tr)
print("  K-Means: OK (ver visualización de centroides)")

# Predicciones CNN para métricas
y_pred_cnn_prob = modelo_cnn.predict(X_test_cnn, verbose=0)
y_pred_cnn = np.argmax(y_pred_cnn_prob, axis=1)


# ── 7. MÉTRICAS Y VISUALIZACIONES ────────────────────────────
print("\n[5/5] Generando métricas y visualizaciones...")

# ── 7.1 Curvas de entrenamiento ────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('CNN TecnoForms - Curvas de Entrenamiento', fontsize=14, fontweight='bold')

axes[0].plot(historia.history['accuracy'],    label='Train', color='#2196F3', linewidth=2)
axes[0].plot(historia.history['val_accuracy'], label='Validación', color='#FF5722', linewidth=2)
axes[0].set_title('Accuracy por Época')
axes[0].set_xlabel('Época'); axes[0].set_ylabel('Accuracy')
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[0].set_ylim([0.9, 1.0])

axes[1].plot(historia.history['loss'],    label='Train', color='#2196F3', linewidth=2)
axes[1].plot(historia.history['val_loss'], label='Validación', color='#FF5722', linewidth=2)
axes[1].set_title('Loss por Época')
axes[1].set_xlabel('Época'); axes[1].set_ylabel('Loss')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('02_curvas_entrenamiento.png', dpi=150, bbox_inches='tight')
plt.close()

# ── 7.2 Matriz de confusión CNN ────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred_cnn)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=range(10), yticklabels=range(10))
ax.set_title(f'Matriz de Confusión - CNN (Accuracy: {acc_test*100:.2f}%)',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Predicción'); ax.set_ylabel('Real')
plt.tight_layout()
plt.savefig('03_confusion_matrix_cnn.png', dpi=150, bbox_inches='tight')
plt.close()

# ── 7.3 Comparación de modelos ─────────────────────────────
modelos  = ['CNN\n(Red Neuronal)', 'SVM\n(RBF Kernel)', 'KNN\n(k=5)']
accuracy = [acc_test, acc_svm, acc_knn]
colores  = ['#1976D2', '#43A047', '#FB8C00']

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(modelos, [a*100 for a in accuracy], color=colores,
              width=0.5, edgecolor='white', linewidth=1.5)
for bar, acc in zip(bars, accuracy):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'{acc*100:.2f}%', ha='center', va='bottom',
            fontsize=13, fontweight='bold')
ax.set_ylim([90, 100])
ax.set_title('Comparación de Modelos - TecnoForms', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy (%)')
ax.grid(axis='y', alpha=0.3)
ax.axhline(y=99, color='red', linestyle='--', alpha=0.5, label='Objetivo: 99%')
ax.legend()
plt.tight_layout()
plt.savefig('04_comparacion_modelos.png', dpi=150, bbox_inches='tight')
plt.close()

# ── 7.4 Predicciones correctas e incorrectas ──────────────
incorrectas = np.where(y_pred_cnn != y_test)[0]

fig, axes = plt.subplots(2, 10, figsize=(18, 4))
fig.suptitle('Predicciones de la CNN - Correctas (verde) vs Incorrectas (rojo)',
             fontsize=13, fontweight='bold')
for i in range(10):
    # Fila 0: correctas
    idx_ok = np.where(y_pred_cnn == y_test)[0][i]
    axes[0, i].imshow(X_test_raw[idx_ok], cmap='gray')
    axes[0, i].set_title(f'✓ {y_test[idx_ok]}', color='green', fontsize=8)
    axes[0, i].axis('off')
    # Fila 1: incorrectas
    idx_err = incorrectas[i]
    axes[1, i].imshow(X_test_raw[idx_err], cmap='gray')
    axes[1, i].set_title(f'R:{y_test[idx_err]} P:{y_pred_cnn[idx_err]}',
                         color='red', fontsize=8)
    axes[1, i].axis('off')
plt.tight_layout()
plt.savefig('05_predicciones_visuales.png', dpi=150, bbox_inches='tight')
plt.close()

# ── 7.5 Centroides K-Means ────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
fig.suptitle('K-Means: Centroides de Clusters (Representaciones Promedio)',
             fontsize=13, fontweight='bold')
for i, ax in enumerate(axes.flat):
    centroide = kmeans.cluster_centers_[i].reshape(28, 28)
    ax.imshow(centroide, cmap='viridis')
    ax.set_title(f'Cluster {i}')
    ax.axis('off')
plt.tight_layout()
plt.savefig('06_kmeans_centroides.png', dpi=150, bbox_inches='tight')
plt.close()


# ── 8. REPORTE FINAL ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  REPORTE FINAL - TecnoForms")
print("=" * 60)

report_cnn = classification_report(y_test, y_pred_cnn,
                                    target_names=[f"Dígito {i}" for i in range(10)])
print("\nCNN - Classification Report:")
print(report_cnn)

# Métricas consolidadas
metricas = {
    'CNN': {
        'accuracy':  accuracy_score(y_test, y_pred_cnn),
        'precision': precision_score(y_test, y_pred_cnn, average='weighted'),
        'recall':    recall_score(y_test, y_pred_cnn, average='weighted'),
        'f1':        f1_score(y_test, y_pred_cnn, average='weighted'),
    },
    'SVM': {
        'accuracy':  accuracy_score(y_te, y_pred_svm),
        'precision': precision_score(y_te, y_pred_svm, average='weighted'),
        'recall':    recall_score(y_te, y_pred_svm, average='weighted'),
        'f1':        f1_score(y_te, y_pred_svm, average='weighted'),
    },
    'KNN': {
        'accuracy':  accuracy_score(y_te, y_pred_knn),
        'precision': precision_score(y_te, y_pred_knn, average='weighted'),
        'recall':    recall_score(y_te, y_pred_knn, average='weighted'),
        'f1':        f1_score(y_te, y_pred_knn, average='weighted'),
    }
}

print("\n┌────────────────────────────────────────────────────────────┐")
print("│  Modelo     │ Accuracy │ Precision │ Recall  │  F1-Score  │")
print("├────────────────────────────────────────────────────────────┤")
for nombre, m in metricas.items():
    print(f"│  {nombre:<10} │  {m['accuracy']:.4f}  │   {m['precision']:.4f}  │ {m['recall']:.4f}  │   {m['f1']:.4f}   │")
print("└────────────────────────────────────────────────────────────┘")

print("\n  Imágenes generadas:")
for f in ['01_muestras_dataset.png', '02_curvas_entrenamiento.png',
          '03_confusion_matrix_cnn.png', '04_comparacion_modelos.png',
          '05_predicciones_visuales.png', '06_kmeans_centroides.png']:
    print(f"    ✓ {f}")

print("\n  Modelo guardado: modelo_tecnoforms_cnn.h5")
modelo_cnn.save('modelo_tecnoforms_cnn.h5')

print("\n" + "=" * 60)
print("  Ejecución completada exitosamente.")
print("=" * 60)