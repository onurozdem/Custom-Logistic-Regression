class DatasetRateControl:
    def __init__(self, train_rate, validation_rate, test_rate):
        self.train_rate = train_rate
        self.validation_rate = validation_rate
        self.test_rate = test_rate

    def dataset_rate_check(self):
        """
        konfigürasyonlarda verilen dataset parçalama oranlarının tutarlılığının kontorlünün yapıldığı fonksiyon
        """
        if self.train_rate + self.validation_rate + self.test_rate == 100:
            print("Dataset Split Rates are OK.")
        else:
            raise Exception("Check Dataset Split Rates. Make sure train, validation and test rates sum equal 100.")