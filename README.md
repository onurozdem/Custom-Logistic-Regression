# Custom Logistic Regression

## Gereklilikler
Bu proje Python 3.12.12 ile geliştirilmiştir.
kütüphane kurulumları projenin ana dizininde yer alan requirements.txt ile ```pip install -r requirements.txt``` komutuyla sağlanmaktadır.


## Kabuller
Bu proje sadece bir veri seti dosyası ile birlikte çalışmaktadır. Başka veri setleri kullanılacaksa bir dosya içerisinde toplanıp train, validation ve test veri setleri ayrımı oranları ile belirtilmelidir.

Tensorflow ile çalışacak şekilde gelliştirilmiştir. Örneğin veri setlerini parçalayan ve dönen fonksiyon tensor nesnesi olarka veri setlerini dönmüştür.
metric hesaplamasında bu proje şu an lojistik regresyon için accuracy precision recall ve f1_score hesaplamasını desteklemektedir. config dosyasında buna göre ayar belirtilmeli farklı bir metric gelirse bunu hesaplamayacaktır.

Bu proje eğitim sürecinde sadece SGD ile ağırlık güncellemesi yapmak üzere geliştirilmiştir. Bu konuda farklı yetkinlikler kazandırılmak isteniyorsa <work_directory>/models/LogisticRegression/model.py dosyasına ilgili fonksiyon geliştirilip sınıfın ana fonksiyonunda bunu karşılayacak şekilde kontrol yaptırarak yeni işlem metotları eklenebilir.

Sınıflar geliştirilirken hem ard arda kullanmaya yönelik fonksiyonlar değişken return edecek şekilde hem de bağımsız çalışması için fonksiyonlarda kullanılacak verilerin kaydedilmesi şeklinde 2 özellikle oluşturulmuştur.

Projenin ayarları çalıştırmadan önce project_config.yaml üzerinden değiştirilebilir.


## Çalıştırma
Kolay çalıştırma için:

```python easy_run.py```

Sıralı çalıştırma için:
```
    -   Veri Seti Hazırlığı:
        python data_split.py
    -   Eğitim:
        python train.py
    -   Değerlendirme:
        python eval.py
```

Dosya Yapısı:

```
 |- datasets/
 |- models/
    |- LogisticRegression/
        |- Activition/
            |- Sigmoid.py
        |- Evaluate/
            |- EvaluateMetric.py
        |- Loss/
            |- CrossEntropy.py
        |- model.py
 |- rapor
 |- results
 |- utils
    |- config_parser.py
    |- data_reader.py
    |- dataset_rate_control.py
 |- visualisations
    |- project_visualisation.py
 |- data_split.py
 |- easy_run.py
 |- eval.py
 |- project_config.yaml
 |- ReadMe.txt
 |- requirements.txt
 |- train.py
```