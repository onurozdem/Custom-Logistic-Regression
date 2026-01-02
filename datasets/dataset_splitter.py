import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler

class DatasetSplitter:
    """
    Verilen veri setini eğitim, doğrulama, test aşamaları için gerekli veri bölmesini gerçekleştirmesi için var olan sınıf ek olarak ölçkeleme ve dğeişken türetme de gerçekleştirmektedir.
    """
    def __init__(self, dataset_file, split_mode, train_rate, validation_rate, test_rate, work_directory):
        self.dataset_file = dataset_file
        self.train_rate = train_rate
        self.validation_rate = validation_rate
        self.test_rate = test_rate
        self.work_directory = work_directory

        self.dataset = pd.read_csv(dataset_file, header=None)

        if split_mode == 'sequential':
            self.split_data = self.split_data_sequential

    def split_data_sequential(self):
        """
        hem dosyaya kaydediyor hem de sınıf olarak kullanıma uygun
        :return: eğitim, doğrulama ve test aşamaları için veri setlerini numpy olarak döner
        """
        try:
            X_df = self.dataset.iloc[:, :-1]
            X_df['X1_times_X2'] = self.dataset.iloc[:, 0] * self.dataset.iloc[:, 1]
            X_np = X_df.values.astype(np.float32)
            #X_np = self.dataset.iloc[:, :-1].values.astype(np.float32)
            y_np = self.dataset.iloc[:, -1].values.reshape(-1, 1).astype(np.float32)

            scaler = MinMaxScaler()
            X_np = scaler.fit_transform(X_np)

            dataset_size = X_np.shape[0]
            # Boyutları hesaplama
            train_size = int(dataset_size * self.train_rate / 100)
            val_size = int(dataset_size * self.validation_rate / 100)


            # Eğitim Seti (0'dan train_size'a kadar)
            X_train_np = X_np[:train_size]
            y_train_np = y_np[:train_size]

            # Doğrulama Seti (train_size'dan (train_size + val_size)'a kadar)
            X_val_np = X_np[train_size:train_size + val_size]
            y_val_np = y_np[train_size:train_size + val_size]

            # Test Seti (Kalan tüm satırlar)
            X_test_np = X_np[train_size + val_size:]
            y_test_np = y_np[train_size + val_size:]

            # Veri setlerini TensorFlow tensörlerine dönüştürme
            X_train = tf.constant(X_train_np, dtype=tf.float32)
            y_train = tf.constant(y_train_np, dtype=tf.float32)
            X_val = tf.constant(X_val_np, dtype=tf.float32)
            y_val = tf.constant(y_val_np, dtype=tf.float32)
            X_test = tf.constant(X_test_np, dtype=tf.float32)
            y_test = tf.constant(y_test_np, dtype=tf.float32)

            np.save(self.work_directory + "/datasets/X_train.npy", X_train_np)
            np.save(self.work_directory + "/datasets/y_train.npy", y_train_np)
            np.save(self.work_directory + "/datasets/X_val.npy", X_val_np)
            np.save(self.work_directory + "/datasets/y_val.npy", y_val_np)
            np.save(self.work_directory + "/datasets/X_test.npy", X_test_np)
            np.save(self.work_directory + "/datasets/y_test.npy", y_test_np)

            print("Data split OK.")

            return X_np, y_np, X_train, y_train, X_val, y_val, X_test, y_test
        except Exception as e:
            raise(e)
