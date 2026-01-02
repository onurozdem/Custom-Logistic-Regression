from utils import config_parser as cp
from visualisations.project_visualisation import ProjectVisualisation as vis
from datasets import dataset_splitter as ds
from models.LogisticRegression import model as lg
from models.LogisticRegression.Evaluate import EvaluateMetrics as em

try:
    """
    tüm adımların bir araya getirilerek kolay çalıştırmanın sağlanması için kullanılan fonksiyondur.
    """
    configs = cp.ConfigParser().read_config()
    visualisation = vis(work_directory=configs["project"]["work_directory"])
    eval_metric = em.EvaluateMetrics()

    X, y, X_train, y_train, X_val, y_val, X_test, y_test = ds.DatasetSplitter(dataset_file=configs["datasets"]["full_path"],
                                                                              split_mode="sequential",
                                                                              train_rate=configs["datasets"]["train_rate"],
                                                                              validation_rate=configs["datasets"]["validation_rate"],
                                                                              test_rate=configs["datasets"]["test_rate"],
                                                                              work_directory=configs["project"]["work_directory"]).split_data()

    exams = X[:, 0:2]
    visualisation.two_class_visualisation(exams, y)

    log_reg_model = lg.Model(weights_update_method = configs["model"]["weights_update_method"],
                                   learning_rate =configs["model"]["learning_rate"],
                                   epochs = configs["model"]["epochs"],
                                   X_train = X_train,
                                   y_train = y_train,
                                   X_validation = X_val,
                                   y_validation = y_val,
                                   X_test = X_test,
                                   y_test = y_test,
                                   work_directory = configs["project"]["work_directory"],
                                   cls_load=True)

    visualisation.train_validation_loss_history(log_reg_model.epoch_indices, log_reg_model.train_loss_history,
                                                log_reg_model.val_loss_history)

    # Tahmin Olasılıkları
    y_pred_train = log_reg_model.forward_pass_tf(log_reg_model.X_train, log_reg_model.final_weights)
    y_pred_val = log_reg_model.forward_pass_tf(log_reg_model.X_validation, log_reg_model.final_weights)
    y_pred_test = log_reg_model.forward_pass_tf(log_reg_model.X_test, log_reg_model.final_weights)

    print("\n--- Model Performans Metrikleri ---")

    # Eğitim Metrikleri
    train_metrics = eval_metric.evaluate_metrics(log_reg_model.y_train, y_pred_train,
                                                 configs["model"]["evaluate_metrics"],
                                                 configs["model"]["metric_threshold"])
    acc_tr = train_metrics["accuracy"]
    prec_tr = train_metrics["precision"]
    rec_tr = train_metrics["recall"]
    f1_tr = train_metrics["f1_score"]
    print(f"\nEğitim Seti (Train):")
    print(f"  - Accuracy: {acc_tr:.4f}, Precision: {prec_tr:.4f}, Recall: {rec_tr:.4f}, F1-Score: {f1_tr:.4f}")

    # Doğrulama Metrikleri
    val_metrics = eval_metric.evaluate_metrics(log_reg_model.y_validation, y_pred_val,
                                               configs["model"]["evaluate_metrics"],
                                               configs["model"]["metric_threshold"])
    acc_val = val_metrics["accuracy"]
    prec_val = val_metrics["precision"]
    rec_val = val_metrics["recall"]
    f1_val = val_metrics["f1_score"]
    print(f"\nDoğrulama Seti (Validation):")
    print(f"  - Accuracy: {acc_val:.4f}, Precision: {prec_val:.4f}, Recall: {rec_val:.4f}, F1-Score: {f1_val:.4f}")

    # Test Metrikleri
    test_metrics = eval_metric.evaluate_metrics(log_reg_model.y_test, y_pred_test, configs["model"]["evaluate_metrics"],
                                                configs["model"]["metric_threshold"])
    acc_test = test_metrics["accuracy"]
    prec_test = test_metrics["precision"]
    rec_test = test_metrics["recall"]
    f1_test = test_metrics["f1_score"]
    print(f"\nTest Seti (Test):")
    print(f"  - Accuracy: {acc_test:.4f}, Precision: {prec_test:.4f}, Recall: {rec_test:.4f}, F1-Score: {f1_test:.4f}")
    a = 1


except Exception as e:
    raise(e)