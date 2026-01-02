import numpy as np

class EvaluateMetrics:

    def evaluate_metrics(self, y_true, y_pred, metrics, threshold):
        """
        tahmin ve gerçek değeri kullanarak verilen metriklerini hesaplamak için oluşturulan sınıftır.
        :param y_true: gerçek hedef değişken değeri
        :param y_pred: tahmin edilmiş hedef dğeişken değeri
        :param metrics: hesaplanması istenen metrikler: desteklenen değerler, accuracy, precision, recall, f1_score
        :param threshold: sınıf atamasında kesme değeridir.
        :return: hesaplanması istenen metriklerin sonucu
        """

        # Tensörden numpy'a çevirme
        y_true = y_true.numpy()
        y_pred_prob = y_pred.numpy()
        y_pred_class = (y_pred_prob >= threshold).astype(int)

        # KConfusion Matrix Bileşenleri
        TP = np.sum((y_true == 1) & (y_pred_class == 1))
        TN = np.sum((y_true == 0) & (y_pred_class == 0))
        FP = np.sum((y_true == 0) & (y_pred_class == 1))
        FN = np.sum((y_true == 1) & (y_pred_class == 0))

        metrics_results = {}
        # Metriklerin hesaplanması
        for metric in metrics:
            metric_function_name = "evaluate_" + metric
            metric_function = getattr(self, metric_function_name)
            if metric == "accuracy":
                metric_result = metric_function(TP, TN, y_true)
            elif metric == "precision":
                metric_result = metric_function(TP, FP)
            elif metric == "recall":
                metric_result = metric_function(TP, FN)
            elif metric == "f1_score":
                metric_result = metric_function(TP, FP, FN)
            else:
                metric_result = 0
            metrics_results[metric] = metric_result

        return metrics_results

    def evaluate_accuracy(self, TP, TN, y_true):
        return (TP + TN) / len(y_true)

    def evaluate_precision(self, TP, FP):
        return TP / (TP + FP) if (TP + FP) > 0 else 0

    def evaluate_recall(self, TP, FN):
        return TP / (TP + FN) if (TP + FN) > 0 else 0

    def evaluate_f1_score(self, TP, FP, FN):
        return 2 * ((TP / (TP + FP) if (TP + FP) > 0 else 0) * (TP / (TP + FN) if (TP + FN) > 0 else 0)) / ((TP / (TP + FP) if (TP + FP) > 0 else 0) + (TP / (TP + FN) if (TP + FN) > 0 else 0)) if ((TP / (TP + FP) if (TP + FP) > 0 else 0) + (TP / (TP + FN) if (TP + FN) > 0 else 0)) > 0 else 0

