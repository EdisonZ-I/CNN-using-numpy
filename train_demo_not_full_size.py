import time
from pathlib import Path

import data_pipeline
from CNN_class import CNN


DATASET = "cifar"  # "mnist" or "cifar"
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.05
INIT_SEED = 0

# conv channels, hidden sizes, train count, validation count
SETTINGS = {
    "mnist": ([8, 16], [64], 3000, 500),
    "cifar": ([16, 32], [64], 3000, 500),
}


if __name__ == "__main__":
    here = Path(__file__).parent
    assets = here / "assets"
    conv_channel_list, hidden_size_list, train_count, val_count = SETTINGS[DATASET]

    print("loading", DATASET, "...")
    if DATASET == "mnist":
        prepared = data_pipeline.prepare_mnist_for_cnn(assets, val_ratio = 0.1, seed = 2)
    else:
        prepared = data_pipeline.prepare_cifar10_arrays(data_pipeline.load_cifar10(assets / "cifar-10-batches-py"), val_ratio = 0.1, seed = 2)

    x_train, y_train = prepared["x_train"][:train_count], prepared["y_train"][:train_count]
    x_val, y_val = prepared["x_val"][:val_count], prepared["y_val"][:val_count]

    net = CNN(num_classes = 10)
    net.network_init(conv_channel_list, hidden_size_list, input_shape = prepared["image_shape"])
    net.parameter_init(seed = INIT_SEED)
    print("new net: conv", conv_channel_list, "-> FC", hidden_size_list, "-> 10,  train on", train_count, "images, val", val_count)

    start_time = time.time()
    net.train_minibatch(EPOCHS, x_train, y_train, x_val, y_val, batch_size = BATCH_SIZE, learning_rate_local = LEARNING_RATE,
                        print_batch_every = 15)

    print("\n epoch   train loss   train acc   val loss   val acc")
    for entry in net.history:
        print("%5d   %10.4f   %8.1f%%   %8.4f   %6.1f%%" % (
            entry["epoch"], entry["train_loss"], entry["train_accuracy"] * 100, entry["val_loss"], entry["val_acc"] * 100))
    print("\ntotal time %.0f s" % (time.time() - start_time))
