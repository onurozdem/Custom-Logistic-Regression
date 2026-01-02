from utils import config_parser as cp
from utils import data_reader as dr
from models.LogisticRegression import model as lg

def train_model():
    """
    Modelin eğitim süreçlerini tetiklemek için kullanılan fonksiyondur.
    """
    configs = cp.ConfigParser().read_config()
    X_train, y_train, X_val, y_val, X_test, y_test = dr.read_train_val_test_data_as_tf(configs["project"]["work_directory"])

    lg.Model(weights_update_method = configs["model"]["weights_update_method"],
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

if __name__ == "__main__":
    train_model()