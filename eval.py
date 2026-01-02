import pandas as pd
from utils import config_parser as cp
from utils import data_reader as dr
from models.LogisticRegression.Evaluate import EvaluateMetrics as em
from visualisations.project_visualisation import ProjectVisualisation as vis
from models.LogisticRegression import model as lg

def evaluate_model():
    """
    Eğitim sonrası eğitim, doğrulama ve test aşamalarının accuracy, precission, recall, F1 skor ve eğitim, doğrulama kayıp eğrilerinin hesaplandığı foksiyondur.
    :return:
    """
    configs = cp.ConfigParser().read_config()
    visualisation = vis(work_directory=configs["project"]["work_directory"])
    eval_metric = em.EvaluateMetrics()

    X_train, y_train, X_val, y_val, X_test, y_test = dr.read_train_val_test_data_as_tf(configs["project"]["work_directory"])
    train_loss_history, val_loss_history, final_weights, epoch_indices = dr.read_train_and_validation_results(work_directory=configs["project"]["work_directory"])
    
    visualisation.train_validation_loss_history(epoch_indices, train_loss_history,
                                                val_loss_history)

    log_reg_model = lg.Model(weights_update_method=configs["model"]["weights_update_method"],
                             learning_rate=configs["model"]["learning_rate"],
                             epochs=configs["model"]["epochs"],
                             X_train=X_train,
                             y_train=y_train,
                             X_validation=X_val,
                             y_validation=y_val,
                             X_test=X_test,
                             y_test=y_test,
                             work_directory=configs["project"]["work_directory"],
                             cls_load=False)

    # Tahmin Olasılıkları
    y_pred_train = log_reg_model.forward_pass_tf(X_train, final_weights)
    y_pred_val = log_reg_model.forward_pass_tf(X_val, final_weights)
    y_pred_test = log_reg_model.forward_pass_tf(X_test, final_weights)

    print("\n--- Model Performans Metrikleri ---")

    # Eğitim Metrikleri
    train_metrics = eval_metric.evaluate_metrics(y_train, y_pred_train,
                                                 configs["model"]["evaluate_metrics"],
                                                 configs["model"]["metric_threshold"])
    pd.DataFrame([train_metrics]).to_csv(configs["project"]["work_directory"] + '/results/train_metrics.csv', index=False)
    acc_tr = train_metrics["accuracy"]
    prec_tr = train_metrics["precision"]
    rec_tr = train_metrics["recall"]
    f1_tr = train_metrics["f1_score"]
    print(f"\nEğitim Seti (Train):")
    print(f"  - Accuracy: {acc_tr:.4f}, Precision: {prec_tr:.4f}, Recall: {rec_tr:.4f}, F1-Score: {f1_tr:.4f}")

    # Doğrulama Metrikleri
    val_metrics = eval_metric.evaluate_metrics(y_val, y_pred_val,
                                               configs["model"]["evaluate_metrics"],
                                               configs["model"]["metric_threshold"])
    pd.DataFrame([val_metrics]).to_csv(configs["project"]["work_directory"] + '/results/val_metrics.csv', index=False)
    acc_val = val_metrics["accuracy"]
    prec_val = val_metrics["precision"]
    rec_val = val_metrics["recall"]
    f1_val = val_metrics["f1_score"]
    print(f"\nDoğrulama Seti (Validation):")
    print(f"  - Accuracy: {acc_val:.4f}, Precision: {prec_val:.4f}, Recall: {rec_val:.4f}, F1-Score: {f1_val:.4f}")

    # Test Metrikleri
    test_metrics = eval_metric.evaluate_metrics(y_test, y_pred_test, configs["model"]["evaluate_metrics"],
                                                configs["model"]["metric_threshold"])
    pd.DataFrame([test_metrics]).to_csv(configs["project"]["work_directory"] + '/results/test_metrics.csv', index=False)
    acc_test = test_metrics["accuracy"]
    prec_test = test_metrics["precision"]
    rec_test = test_metrics["recall"]
    f1_test = test_metrics["f1_score"]
    print(f"\nTest Seti (Test):")
    print(f"  - Accuracy: {acc_test:.4f}, Precision: {prec_test:.4f}, Recall: {rec_test:.4f}, F1-Score: {f1_test:.4f}")

if __name__ == "__main__":
    evaluate_model()