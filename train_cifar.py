from pathlib import Path

import data_pipeline
from standard_train import train_and_save, check_split


EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.05
LR_HALF_EVERY = 5
CONV_CHANNEL_LIST = [32, 64, 128]
HIDDEN_SIZE_LIST = [128]
VAL_RATIO = 0.1
DATA_SEED = 2


if __name__ == "__main__":
    here = Path(__file__).parent
    save_folder = here / "runs" / "cifar"
    check_split(save_folder, VAL_RATIO, DATA_SEED)

    print("loading CIFAR-10 ...")
    prepared = data_pipeline.prepare_cifar10_arrays(
        data_pipeline.load_cifar10(here / "assets" / "cifar-10-batches-py"), VAL_RATIO, DATA_SEED
    )

    train_and_save(prepared, save_folder, VAL_RATIO, DATA_SEED, CONV_CHANNEL_LIST, HIDDEN_SIZE_LIST,
                   EPOCHS, batch_size = BATCH_SIZE, learning_rate = LEARNING_RATE, lr_half_every = LR_HALF_EVERY)
