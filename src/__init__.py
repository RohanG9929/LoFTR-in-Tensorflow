import os

# The model and its saved weights use Keras 2. Newer TensorFlow releases default
# to Keras 3, so ask for the Keras 2 package (tf-keras) before tf.keras is used.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
