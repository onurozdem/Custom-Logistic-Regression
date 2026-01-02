import random as rn
import numpy as np
import pandas as pd
import tensorflow as tf
from models.LogisticRegression.Activation.Sigmoid import Sigmoid as s
from models.LogisticRegression.Loss.CrossEntropy import CrossEntropy as ce

class Model:
    """
    LogisticRegression modelinin kullanımı için oluşturma ve tetikleme sınıfıdır.
    """
    def __init__(self, weights_update_method, learning_rate, epochs, X_train, y_train, X_validation, y_validation, X_test, y_test, work_directory, cls_load=False):
        """

        :param weights_update_method: Eğitim sırasında ağırlık güncellemeyi belirler. Şu an sadece SGD değerini destekler
        :param learning_rate: ağırlık hesaplamaları aşamasında kullanılan öğrenme oranıdır
        :param epochs: kaç döngüde eğitim gerçekeleşecek onu belirler
        :param X_train: öğrenme özellikleri
        :param y_train: öğrenme hedef dğeişekeni
        :param X_validation: doğrulama özellikleri
        :param y_validation: doğrulama hedef değişkeni
        :param X_test: test özellikleri
        :param y_test: test hedef değişkeni
        :param work_directory: projenin çalıştığı dizin
        :param cls_load: sınıfı model eğitimimi yoksa sadece sınıf fonksiyonları için kullanılacağını belirler
        """
        self.weights_update_method = weights_update_method
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.X_train = X_train
        self.y_train = y_train
        self.X_validation = X_validation
        self.y_validation = y_validation
        self.X_test = X_test
        self.y_test = y_test
        self.work_directory = work_directory


        self.train_loss_history = []
        self.val_loss_history = []
        self.epoch_indices = []

        #Başlangıç ağırlığı rastgele set edilir
        SEED = 40
        np.random.seed(SEED)

        #Tohumunu Sabitleme
        rn.seed(SEED)
        tf.random.set_seed(SEED)

        self.weights = tf.Variable(tf.random.normal(shape=[X_train.shape[1], 1], stddev=0.01, dtype=tf.float32), name="Weights")

        if self.weights_update_method == 'SGD' and cls_load == True:
            self.train_with_SGD()

    def train_with_SGD(self):
        """
        çalışma kapsamında SGD ağırlık hesaplaması ile birlikte eğitim adımlarını belirlenen epoch değerinde gerçekleştiren fonsksiyondur. her bir iterasyonda ağırlıkları günceller ve eğitim doğrulama adımlarının kayıp fonksiyonları kaydını yapar
        :return:
        """
        print("\n--- TensorFlow Özel SGD Eğitim Döngüsü Başlatılıyor ---")
        self.train_loss_history = []
        self.val_loss_history = []
        self.epoch_indices = []

        for epoch in range(self.epochs):
            epoch_train_losses = []

            # Eğitim satır satır sürdürülür
            for i in tf.range(tf.shape(self.X_train)[0]):
                self.ce = ce()
                x_row = self.X_train[i:i + 1]  # [1, 3]
                y_row_true = self.y_train[i:i + 1]  # [1, 1]

                with tf.GradientTape() as tape:
                    # Tahmin
                    y_pred = self.forward_pass_tf(x_row, self.weights)
                    # Kayıp Hesaplama
                    #loss = self.ce.cross_entropy_loss(y_row_true, y_pred)
                    loss = self.ce.custom_cross_entropy_loss_with_l2(y_row_true, y_pred, self.weights)
                    epoch_train_losses.append(loss.numpy()[0, 0])

                # Gradyan Hesaplama (dL/dW)
                gradients = tape.gradient(loss, [self.weights])
                grad_W = tf.clip_by_value(gradients[0], -1.0, 1.0)
                #grad_W = gradients[0]

                # Ağırlık Güncellemesi: W = W - learning_rate * grad_W
                self.weights.assign_sub(self.learning_rate * grad_W)

            # Ortalama Eğitim Kaybı Kaydı
            avg_train_loss = np.mean(epoch_train_losses)
            self.train_loss_history.append(avg_train_loss)
            self.epoch_indices.append(epoch + 1)

            # 2. Doğrulama Kaybı Hesaplama
            y_pred_val = self.forward_pass_tf(self.X_validation, self.weights)
            #val_loss = self.ce.cross_entropy_loss(self.y_validation, y_pred_val)
            val_loss = self.ce.custom_cross_entropy_loss_with_l2(self.y_validation, y_pred_val, self.weights)
            avg_val_loss = tf.reduce_mean(val_loss).numpy()
            self.val_loss_history.append(avg_val_loss)

            if (epoch + 1) % 1 == 0:
                print(
                    f"Epoch {epoch + 1}/{self.epochs} | Eğitim Kaybı: {avg_train_loss:.4f} | Doğrulama Kaybı: {avg_val_loss:.4f}")

        self.final_weights = self.weights
        print("--- Eğitim Tamamlandı ---")

        self.save_results()

    def save_results(self):
        """
        eğitim, doğrulama kayıp değerlerini, eğitim sonucunda oluşan son dğeişken ağırlıklarını ve epoch index sayısını kaydeden fonksiyondur
        :return:
        """
        pd.DataFrame({"train_loss": self.train_loss_history}).to_csv(self.work_directory + "/results/train_loss.csv", index=False)
        pd.DataFrame({"val_loss": self.val_loss_history}).to_csv(self.work_directory + "/results/val_loss.csv", index=False)
        pd.DataFrame(self.final_weights, columns=["final_weights"]).to_csv(self.work_directory + "/results/final_weights.csv", index=False)
        pd.DataFrame(self.epoch_indices, columns=["epoch_indices"]).to_csv(self.work_directory + "/results/epoch_indices.csv", index=False)

    @tf.function
    def forward_pass_tf(self, features, weights):
        """
        değiştirilmiş ağırlık ile birlikte aktivasyon fonksiyonunu kullanarak hedef değişken tahimininde bulunur
        :param features: özelliklerin değerlerini ifade eder
        :param weights: değişken ağırlarını ifade eder
        :return: değitirlmiş ağırlıklarla birlikte aktivasyon fonksiyonu yardımıyla hedef değişken tahmininin sonucu döndürülür
        """
        self.s = s()
        # Doğrusal Toplam: z = X * W
        z = tf.matmul(features, weights)
        # Aktivasyon: ŷ = sigmoid(z)
        y_pred = self.s.sigmoid(z)
        return y_pred
