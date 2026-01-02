import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class ProjectVisualisation:
    """"
    Projede kullanılan görselleştirmelerin merkezileştirildiği sınıftır.
    """
    def __init__(self, work_directory):
        self.work_directory = work_directory

    def two_class_visualisation(self, X, y):
        """"
        Verilen iki boyutlu verinin hedef değişken üzerinde dağılımını görselleştirmek için kullanılmaktadır.
        :param X list: hedef değişken dışındaki özellikler
        :param y list: hedef değişken
        """

        # X'in sütunlarını isimlendiriyoruz.
        df_features = pd.DataFrame(X, columns=['1. Sınav', '2. Sınav'])

        # y dizisini isimlendiriyoruz
        df_target = pd.DataFrame(y, columns=['Sınıf'])

        # İki DataFrame'i birleştirme
        df = pd.concat([df_features, df_target], axis=1)
        #Serpilme Grafiği ile Görselleştirme
        plt.figure(figsize=(10, 6))

        # scatterplot fonksiyonu
        # x: X eksenine koyulacak ilk özellik
        # y: Y eksenine koyulacak ikinci özellik
        # hue: Noktaların rengini belirleyecek hedef değişken
        sns.scatterplot(
            x='1. Sınav',
            y='2. Sınav',
            hue='Sınıf',
            data=df,
            s=100,
            alpha=0.7
        )

        # Grafiği düzenleme
        plt.title('Sınav Notlarının Hedef Değişken Üzerinde Dağılımı', fontsize=14)
        plt.xlabel('1.Sınav', fontsize=12)
        plt.ylabel('2.Sınav', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(title='Hedef Sınıfı')

        plt.savefig(self.work_directory + '/results/sınav_notları_sınıf_dağılımı.png')
        plt.show()

    def train_validation_loss_history(self, epoch_indices, train_loss_history, val_loss_history):
        plt.figure(figsize=(10, 6))
        plt.plot(epoch_indices, train_loss_history, label='Eğitim Kaybı', color='blue')
        plt.plot(epoch_indices, val_loss_history, label='Doğrulama Kaybı', color='red', linestyle='--')
        plt.title('Eğitim ve Doğrulama Kaybı Değişimi (TensorFlow Custom Loop)')
        plt.xlabel('Epoch Sayısı')
        plt.ylabel('Ortalama Cross Entropy Kaybı')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig(self.work_directory + '/results/train_validation_loss_history.png')
        plt.show()