"""
Proje: ANN (Yapay Sinir Ağı) ile MNIST Rakam Sınıflandırma

Açıklama:
Bu proje, 0-9 arası el yazısı rakamlardan oluşan MNIST veri setini
bir Yapay Sinir Ağı (ANN) kullanarak sınıflandırmayı amaçlar.

Veri Seti (MNIST):
* İçerik: 0-9 arası el yazısı rakamlar.
* Format: 28x28 piksel, grayscale (gri tonlamalı).
* Boyut: 60.000 eğitim, 10.000 test görüntüsü.

Not: Görüntü işleme teknikleri (Histogram Eq., Gaussian Blur, Canny)
bu projede ön işleme veya analiz için kullanılabilir.
"""

# Import Libraries
import numpy as np
import cv2 # OpenCV kütüphanesi
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist # MNIST veri seti
from tensorflow.keras.models import Sequential # ANN modeli
from tensorflow.keras.layers import Dense, Dropout # Katmanlar
from tensorflow.keras.optimizers import Adam# Optimizasyon algoritması

# Load MNIST Dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print(f"Training data shape: {x_train.shape}, Training labels shape: {y_train.shape}")

'''
Training data shape: (60000, 28, 28)
Training labels shape: (60000,)
'''
# Image Preprocessing
img = x_train[0]   # İlk eğitim görüntüsü
stages = {'original': img}

# Histogram Equalization
eq = cv2.equalizeHist(img)
stages['Histogram Equalization'] = eq

# Gaussian Blur: gurultu azaltma
blur = cv2.GaussianBlur(img, (5, 5), 0)
stages['Gaussian Blur'] = blur

# Canny ile Kenar Tespiti
edges = cv2.Canny(img, 50, 150)  # Kenar tespiti
stages['Canny Kenarlari'] = edges

# Gorsellestirme
fig, axes = plt.subplots(1, 4, figsize=(15, 5))
axes = axes.flat
for ax, (title, im) in zip(axes, stages.items()):
    ax.imshow(im, cmap='gray')
    ax.set_title(title)
    ax.axis('off')
plt.suptitle('MNIST Image Processing Stages')
plt.tight_layout()
plt.show()

# Preprocessing fonksiyonu
def preprocess_image(img):
    '''
    - histogram equalization
    - gaussian blur
    - canny ile kenar tespiti
    - flattening: 28x28 boyutundan 784 boyutana cevirme
    - normalization: 0-255 araligindan 0-1 araligina cevirme
    '''

    img_eq = cv2.equalizeHist(img) # Histogram Equalization
    img_blur = cv2.GaussianBlur(img_eq, (5, 5), 0) # Gaussian Blur
    img_edges = cv2.Canny(img_blur, 50, 150) # Canny Kenar Tespiti
    features = img_edges.flatten() / 255.0 # Flattening: 28x28 boyutundan 784 boyutana cevirme 
    return features

num_train = 10000
num_test = 2000

x_train = np.array([preprocess_image(img) for img in x_train[:num_train]])
y_train_sub = y_train[:num_train]

x_test = np.array([preprocess_image(img) for img in x_test[:num_test]])
y_test_sub = y_test[:num_test]

# ANN Model Creation
model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)), # ilk katman, 128 noron 28x28=784 boyutunda
    Dropout(0.5), # overfitting'i onlemek icin azaltma katmani
    Dense(64, activation='relu'), # ikinci katman, 64 noron
    Dense(10, activation='softmax') # çıkış katmanı, 10 noron (0-9 arası rakamlar)
])

# Compile Model
model.compile(
    optimizer=Adam(learning_rate=0.001),   # Adam optimizasyon algoritması
    loss='sparse_categorical_crossentropy', # Çok sınıflı çapraz entropi kaybı
    metrics=['accuracy'] # Doğruluk metriği
)
model.summary()

# ANN Model Training
history = model.fit(
    x_train, y_train_sub,
    validation_data=(x_test, y_test_sub),
    epochs=50,
    batch_size=32,
    verbose=2
)

# Evaluate Model Performance
test_loss, test_acc = model.evaluate(x_test, y_test_sub)
print(f'Test Loss: {test_loss}, Test Accuracy: {test_acc}')

# Plot Training History
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()
