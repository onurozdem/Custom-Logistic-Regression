import io
import numpy as np
import pandas as pd
import tensorflow as tf

def read_train_val_test_data_as_tf(work_directory):
    """
    numpy olarak kaydedilmiş eğitim, doğrulama ve test verilerinin tensorflow tensörüne dönüştürülerek okunup modele hazır hale getirildiği fonksiyon
    :param work_directory: config dosyasından gelen projenin çalışma dizini
    :return: eğitim, doğrulama ve test veri setlerinin tensorflow tensörü olarak döndürür
    """
    X_train = tf.constant(np.load(work_directory + "/datasets/X_train.npy"))
    y_train = tf.constant(np.load(work_directory + "/datasets/y_train.npy"))
    X_val = tf.constant(np.load(work_directory + "/datasets/X_val.npy"))
    y_val = tf.constant(np.load(work_directory + "/datasets/y_val.npy"))
    X_test = tf.constant(np.load(work_directory + "/datasets/X_test.npy"))
    y_test = tf.constant(np.load(work_directory + "/datasets/y_test.npy"))

    return X_train, y_train, X_val, y_val, X_test, y_test

def read_train_and_validation_results(work_directory):
    """
    eğitim ve doğrulama adımlarının loss değerlerinin ve eğitim aşamasında elde edilmiş son değişken ağırlıkları tekrar kullanılmak üzere okunduğu fonksiyondur.
    :param work_directory: config dosyasından gelen projenin çalışma dizini
    :return: eğitim, doğrulama loss değerleri ile final değişken ağırlıkları ve epoch indeksini döner
    """
    train_loss_history = pd.read_csv(work_directory + "/results/train_loss.csv")
    val_loss_history = pd.read_csv(work_directory + "/results/val_loss.csv")


    data_np = pd.read_csv(work_directory + "/results/final_weights.csv")

    final_weights = tf.Variable(initial_value=data_np["final_weights"].values.reshape(3, 1), dtype=tf.float32, name="final_weights")
    epoch_indices = pd.read_csv(work_directory + "/results/epoch_indices.csv")

    return train_loss_history, val_loss_history, final_weights, epoch_indices