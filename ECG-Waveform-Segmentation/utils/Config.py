from pathlib import Path


class Config:
    """Configuration for the baseline 1-D U-Net experiment."""

    RESOURCES_DIR = "resources"
    DATA_DIR = "data"
    QTDB_RECORD_DIR = "data/qtdb/physionet.org/files/qtdb/1.0.0/"
    LUDB_RECORD_DIR = "data/physionet.org/files/ludb/1.0.1/"

    P_H = 1
    T_H = 2
    QRS_H = 3
    NUM_CLASSES = 4

    def __init__(self):
        self.dataset = "ludb"
        self.wave_len = 280
        self.channels = 1
        self.fc = 250
        self.seed = 1
        self.batch_size = 32
        self.epochs = 30
        self.lr = 1e-3
        self.kernel_size = 9
        self.conv_channels = 32
        self.train_verbose = 1
        self.refresh()

    def refresh(self):
        self.fname_data = str(Path(self.DATA_DIR) / f"{self.dataset}.pkl")
        self.fname_model = str(Path(self.RESOURCES_DIR) / f"{self.dataset}_unet.keras")
        self.fname_history = str(Path(self.RESOURCES_DIR) / f"{self.dataset}_history.pkl")

    def print(self):
        print("dataset:", self.dataset)
        print("data:", self.fname_data)
        print("model:", self.fname_model)
