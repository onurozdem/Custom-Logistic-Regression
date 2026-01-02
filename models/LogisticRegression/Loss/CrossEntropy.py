import tensorflow as tf

class CrossEntropy:

    @tf.function
    def cross_entropy_loss(self, y_true, y_pred):
        """
        TensorFlow operasyonlarını kullanan Binary Cross-Entropy Kayıp Fonksiyonu.
        :param y_true: gerçek hedef değişken değeri
        :param y_pred: tahmin edilmiş hedef dğeişken değeri
        :return: hesaplanan loss değeri döner
        """
        epsilon = 1e-15
        # Değerleri kırpma (TensorFlow'da tf.clip_by_value)
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        term1 = tf.math.multiply(y_true, tf.math.log(y_pred))
        term2 = tf.math.multiply(tf.math.subtract(1.0, y_true), tf.math.log(tf.math.subtract(1.0, y_pred)))

        # Tek bir örnek için kaybı döndürür
        return tf.math.negative(tf.math.add(term1, term2))

    @tf.function
    def custom_cross_entropy_loss_with_l2(self, y_true, y_pred, weights, lambda_l2=0.01):
        """
        Binary Cross-Entropy ve L2 Düzenlileştirmeyi birleştiren kayıp fonksiyonu.

        :param y_true: gerçek hedef değişken değeri
        :param y_pred: tahmin edilmiş hedef dğeişken değeri
        :param weights: değişkenlerin ağırlıkları
        :param lambda_l2: L2 düzenlileştirme katsayısı (lambda).
        :return: Toplam (Ortalama BCE + L2 Düzenlileştirme) kaybı.
        """
        epsilon = 1e-15

        #Binary Cross-Entropy (BCE) Hesaplama
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        term1 = tf.math.multiply(y_true, tf.math.log(y_pred))
        term2 = tf.math.multiply(tf.math.subtract(1.0, y_true), tf.math.log(tf.math.subtract(1.0, y_pred)))

        #tek bir örnek için kaybı döndürür
        bce_loss_per_sample = tf.math.negative(tf.math.add(term1, term2))

        W = weights
        #Ağırlıkların karesi
        W_squared = tf.square(W)

        #tüm kareleri topla: sum(W^2)
        sum_W_squared = tf.reduce_sum(W_squared)

        # Sonucu 2'ye böl: sum(W^2) / 2
        manual_l2_term = tf.divide(sum_W_squared, 2.0)
        l2_loss = tf.math.multiply(lambda_l2, manual_l2_term)
        # Toplam Kayıp = Ortalama BCE + L2 Kaybı
        total_loss = tf.math.add(bce_loss_per_sample, l2_loss)

        return total_loss
