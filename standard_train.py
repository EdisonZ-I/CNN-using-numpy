from pathlib import Path
import json
import time

import mlp
from CNN_class import CNN


def demo_save_paths(save_folder):
    save_folder = Path(save_folder)
    return (save_folder / "weights.npz", save_folder / "bias.npz", save_folder / "config.json",
            save_folder / "conv.npz", save_folder / "conv_config.json")


def check_split(save_folder, val_ratio, data_seed):
    # Keep validation images out of training when resuming.
    split_path = Path(save_folder) / "data_split.json"
    if split_path.exists():
        with open(split_path, "r", encoding = "utf-8") as file:
            split = json.load(file)
        if split != {"val_ratio": val_ratio, "seed": data_seed}:
            raise ValueError("Use the original validation split or a new save folder.")


def train_and_save(prepared, save_folder, val_ratio, data_seed, conv_channel_list, hidden_size_list,
                   epochs, batch_size = 64, learning_rate = 0.05, lr_half_every = 5, init_seed = 0,
                   record_train_count = 5000, print_batch_every = 100):
    """Train up to the requested total epoch count, resuming if possible."""
    save_folder = Path(save_folder)
    save_folder.mkdir(parents = True, exist_ok = True)
    save_paths = demo_save_paths(save_folder)
    history_path = save_folder / "history.json"

    check_split(save_folder, val_ratio, data_seed)
    mlp.normalization_save(save_folder / "normalization.npz", prepared)
    with open(save_folder / "data_split.json", "w", encoding = "utf-8") as file:
        json.dump({"val_ratio": val_ratio, "seed": data_seed}, file, indent = 2)
    print("train", prepared["x_train"].shape, "val", prepared["x_val"].shape, "test", prepared["x_test"].shape)

    net = CNN(num_classes = 10)
    if save_paths[2].exists():
        net.parameter_load(*save_paths)
        if history_path.exists():
            with open(history_path, "r", encoding = "utf-8") as file:
                net.history = json.load(file)
        print("continue from epoch", net.record_epochs)
    else:
        net.network_init(conv_channel_list, hidden_size_list, input_shape = prepared["image_shape"])
        net.parameter_init(seed = init_seed)
        print("new net", conv_channel_list, hidden_size_list)

    start_time = time.time()
    while net.record_epochs < epochs:
        epoch_learning_rate = learning_rate * 0.5 ** (net.record_epochs // lr_half_every)
        print("epoch", net.record_epochs + 1, "/", epochs, " learning rate", epoch_learning_rate)

        net.train_minibatch(1, prepared["x_train"], prepared["y_train"], prepared["x_val"], prepared["y_val"],
                            batch_size = batch_size, seed = init_seed, learning_rate_local = epoch_learning_rate,
                            save_paths = save_paths, print_batch_every = print_batch_every, record_train_count = record_train_count)

        # train_minibatch saves the weights after each epoch.
        with open(history_path, "w", encoding = "utf-8") as file:
            json.dump(net.history, file, indent = 2)
        print("saved. total time %.1f min" % ((time.time() - start_time) / 60))

    test_loss, test_acc = net.loss_and_accuracy_in_chunks(prepared["x_test"], prepared["y_test"])
    print("done. test (%d images) loss: %.4f  acc: %.4f" % (prepared["y_test"].shape[0], test_loss, test_acc))
    return net
