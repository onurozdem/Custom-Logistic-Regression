from utils import config_parser as cp
from visualisations.project_visualisation import ProjectVisualisation as vis
from datasets import dataset_splitter as ds


def data_split():
    """
    Verilen veri setinin eğitim, doğrulama ve eğitim için uygun formatlarda parçalandığı adımların tetiklendiği fonksiyondur.
    """
    configs = cp.ConfigParser().read_config()
    visualisation = vis(work_directory=configs["project"]["work_directory"])

    X, y, X_train, y_train, X_val, y_val, X_test, y_test = ds.DatasetSplitter(
        dataset_file=configs["datasets"]["full_path"],
        split_mode="sequential",
        train_rate=configs["datasets"]["train_rate"],
        validation_rate=configs["datasets"]["validation_rate"],
        test_rate=configs["datasets"]["test_rate"],
        work_directory=configs["project"]["work_directory"]).split_data()

    exams = X[:, 0:2]
    visualisation.two_class_visualisation(exams, y)


if __name__ == "__main__":
    data_split()