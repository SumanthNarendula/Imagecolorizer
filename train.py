import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ---------------------------
# Load CIFAR-10 dataset
# ---------------------------
(x_train, _), (x_test, _) = tf.keras.datasets.cifar10.load_data()

# Normalize
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Convert to grayscale (input)
x_train_gray = tf.image.rgb_to_grayscale(x_train)
x_test_gray = tf.image.rgb_to_grayscale(x_test)

# Convert tensors to numpy
x_train_gray = x_train_gray.numpy()
x_test_gray = x_test_gray.numpy()

print("Training Data:", x_train_gray.shape, x_train.shape)

# ---------------------------
# Build Generator
# ---------------------------
def build_generator():
    inputs = layers.Input(shape=(32, 32, 1))

    x = layers.Conv2D(64, 3, padding="same")(inputs)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(256, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    outputs = layers.Conv2D(3, 3, padding="same", activation="tanh")(x)

    return models.Model(inputs, outputs)

# ---------------------------
# Build Discriminator
# ---------------------------
def build_discriminator():
    inputs_gray = layers.Input(shape=(32, 32, 1))
    inputs_color = layers.Input(shape=(32, 32, 3))

    x = layers.Concatenate()([inputs_gray, inputs_color])

    x = layers.Conv2D(64, 3, strides=2, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(256, 3, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return models.Model([inputs_gray, inputs_color], outputs)

# ---------------------------
# Compile GAN
# ---------------------------
generator = build_generator()
discriminator = build_discriminator()
discriminator.compile(optimizer="adam", loss="binary_crossentropy")

z = layers.Input(shape=(32, 32, 1))
img = generator(z)
discriminator.trainable = False
valid = discriminator([z, img])
gan = models.Model(z, valid)
gan.compile(optimizer="adam", loss="binary_crossentropy")

# ---------------------------
# Training Loop
# ---------------------------
epochs = 1000
batch_size = 64

for epoch in range(epochs):

    idx = np.random.randint(0, x_train_gray.shape[0], batch_size)
    gray_imgs = x_train_gray[idx]
    real_imgs = x_train[idx]

    fake_imgs = generator.predict(gray_imgs, verbose=0)

    d_loss_real = discriminator.train_on_batch(
        [gray_imgs, real_imgs], np.ones((batch_size, 1))
    )
    d_loss_fake = discriminator.train_on_batch(
        [gray_imgs, fake_imgs], np.zeros((batch_size, 1))
    )
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

    g_loss = gan.train_on_batch(gray_imgs, np.ones((batch_size, 1)))

    if epoch % 100 == 0:
        print(f"Epoch {epoch} | D loss: {d_loss:.4f} | G loss: {g_loss:.4f}")

# ---------------------------
# Save Model
# ---------------------------
generator.save("generator.keras")
print("Model Saved Successfully!")