# test_tf.py
import tensorflow as tf

print("TensorFlow version:", tf.__version__)

# Create a constant
hello = tf.constant("Hello, TensorFlow!")
print("Tensor content:", hello)
