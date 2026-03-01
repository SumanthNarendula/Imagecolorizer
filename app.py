import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

st.title("Image Colorization using Conditional GAN")

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("generator.keras")

generator = load_model()

# Load CIFAR test set only
(_, _), (x_test, _) = tf.keras.datasets.cifar10.load_data()

x_test = x_test.astype("float32") / 255.0
x_test_gray = tf.image.rgb_to_grayscale(x_test).numpy()

num_images = st.slider("Number of Images", 1, 10, 5)

if st.button("Generate Results"):

    idx = np.random.randint(0, x_test_gray.shape[0], num_images)
    test_gray = x_test_gray[idx]
    test_color = generator.predict(test_gray, verbose=0)

    fig = plt.figure(figsize=(15, 5))

    for i in range(num_images):

        plt.subplot(3, num_images, i + 1)
        plt.imshow(test_gray[i].reshape(32, 32), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title("Grayscale")

        plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow((test_color[i] + 1) / 2)
        plt.axis("off")
        if i == 0:
            plt.title("Generated")

        plt.subplot(3, num_images, i + 1 + 2*num_images)
        plt.imshow(x_test[idx[i]])
        plt.axis("off")
        if i == 0:
            plt.title("Real")

    st.pyplot(fig)