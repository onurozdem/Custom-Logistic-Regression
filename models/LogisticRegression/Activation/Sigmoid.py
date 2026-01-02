import numpy as np
import tensorflow as tf

class Sigmoid:

    @tf.function
    def sigmoid(self, z):
        """
        Lojistik regresyon için TensorFlow operasyonlarını kullanan sigmoid aktivasyonu.
        :param z: ağırlıklarla çarpılmış değişken değerleridir
        :return: tek bir örnek için sigmoid hesaplaması sonucunu döner
        """
        return tf.math.divide(1.0, 1.0 + tf.math.exp(tf.math.negative(z)))