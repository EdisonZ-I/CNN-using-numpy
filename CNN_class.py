import numpy as np
from pathlib import Path
import json

import mlp
from mlp import ReLU
from CNN_learning import Conv_forward, Conv_backward, MaxPool2D_, MaxPool2D_backward


class CNN(mlp.NetWork):
    """Conv, ReLU and max pool per block. NetWork handles the flattened output."""

    def network_init(self, conv_channel_list = [8, 16], hidden_size_list = [128, ], input_shape = (1, 28, 28), kernel_size = 3, pool_size = 2):
        if len(conv_channel_list) == 0:
            raise ValueError("need at least one conv block, otherwise just use NetWork")
        super().network_init(hidden_size_list)

        self.conv_channel_list = list(conv_channel_list)
        self.input_shape = tuple(input_shape)
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.num_conv = len(conv_channel_list)
        self.pad = kernel_size // 2
        self.clear_conv_cache()

    def clear_conv_cache(self):
        self.conv_input_list = [None] * self.num_conv
        self.conv_linear_list = [None] * self.num_conv
        self.conv_hidden_list = [None] * self.num_conv  # input to max pool
        self.flat_features = None
        self.pool_shape = None  # needed to reshape the FC gradient

    def flat_size(self):
        _, H, W = self.input_shape
        # Odd kernels preserve H and W. Each pool uses stride = pool_size.
        scale = self.pool_size ** self.num_conv
        return self.conv_channel_list[-1] * (H // scale) * (W // scale)

    def parameter_init(self, seed = 0):
        K = self.kernel_size
        channel_list = [self.input_shape[0]] + self.conv_channel_list
        self.conv_weights_list = [None] * self.num_conv
        self.conv_bias_list = [None] * self.num_conv
        for i in range(self.num_conv):
            rng = np.random.default_rng(seed + 1000 + i)  # Keep conv and FC seeds separate.
            C_in, C_out = channel_list[i], channel_list[i + 1]
            self.conv_weights_list[i] = rng.normal(  loc = 0, scale = np.sqrt(2 / (C_in * K * K)), size = (C_in, C_out, K, K)  )
            self.conv_bias_list[i] = np.zeros((C_out, ))

        super().parameter_init(self.flat_size(), seed)
        self.clear_conv_cache()

    def parameter_save(self, w_path, b_path, config_path, conv_path, conv_config_path):
        super().parameter_save(w_path, b_path, config_path)
        conv_arrays = {}
        for i in range(self.num_conv):
            conv_arrays[f"w_{i}"] = self.conv_weights_list[i]
            conv_arrays[f"b_{i}"] = self.conv_bias_list[i]
        np.savez(conv_path, **conv_arrays)
        with open(conv_config_path, "w", encoding="utf-8") as file:
            json.dump(
                {"conv_channel_list": self.conv_channel_list, "input_shape": self.input_shape, "kernel_size": self.kernel_size, "pool_size": self.pool_size},
                file,
                ensure_ascii=False,
                indent=2,
            )

    def parameter_load(self, w_path, b_path, config_path, conv_path, conv_config_path):
        super().parameter_load(w_path, b_path, config_path)

        with open(conv_config_path, "r", encoding= "utf-8") as file:
            data = json.load(file)
        self.conv_channel_list = data["conv_channel_list"]
        self.input_shape = tuple(data["input_shape"])
        self.kernel_size = data["kernel_size"]
        self.pool_size = data["pool_size"]
        self.num_conv = len(self.conv_channel_list)
        self.pad = self.kernel_size // 2

        with np.load(conv_path, allow_pickle=False) as data:
            self.conv_weights_list = [data[f"w_{i}"] for i in range(self.num_conv)]
            self.conv_bias_list = [data[f"b_{i}"] for i in range(self.num_conv)]

        K = self.kernel_size
        channel_list = [self.input_shape[0]] + self.conv_channel_list
        for i, (c_in, c_out) in enumerate(zip(channel_list, self.conv_channel_list)):
            if self.conv_weights_list[i].shape != (c_in, c_out, K, K) or self.conv_bias_list[i].shape != (c_out,):
                raise ValueError(f"Unexpected weight or bias shape in conv layer {i}")
        if self.weights_list[0].shape[0] != self.flat_size():
            raise ValueError("Flattened output size does not match the first FC layer")

        self.clear_conv_cache()

    def multilayer_loss_and_accuracy_and_softmax(self, features, labels):
        x = features
        for i in range(self.num_conv):
            self.conv_input_list[i] = x
            self.conv_linear_list[i] = Conv_forward(x, self.conv_weights_list[i], self.conv_bias_list[i], stride = 1, pad = self.pad)
            self.conv_hidden_list[i] = ReLU(self.conv_linear_list[i])
            x = MaxPool2D_(self.conv_hidden_list[i], size = self.pool_size, stride = self.pool_size)

        self.pool_shape = x.shape
        self.flat_features = x.reshape(x.shape[0], -1)
        return super().multilayer_loss_and_accuracy_and_softmax(self.flat_features, labels)

    def gradient_and_train(self, softmax, features, labels, learning_rate= 0.05):
        """Use the cached activations from the forward pass on this batch."""
        if self.flat_features is None or self.flat_features.shape[0] != features.shape[0]:
            raise ValueError("run multilayer_loss_and_accuracy_and_softmax on the same features right before gradient_and_train")

        flat_gradient = super().gradient_and_train(softmax, self.flat_features, labels, learning_rate, return_feature_gradient = True)
        d = flat_gradient.reshape(self.pool_shape)

        for i in range(self.num_conv - 1, -1, -1):
            d = MaxPool2D_backward(d, self.conv_hidden_list[i], size = self.pool_size, stride = self.pool_size)
            d = d * (self.conv_linear_list[i] > 0)
            d, w_gradient, b_gradient = Conv_backward(d, self.conv_input_list[i], self.conv_weights_list[i], stride = 1, pad = self.pad)
            self.conv_weights_list[i] -= w_gradient * learning_rate
            self.conv_bias_list[i] -= b_gradient * learning_rate

        return None

    def loss_and_accuracy_in_chunks(self, features, labels, chunk_size = 1000):
        total_loss, total_right = 0.0, 0.0
        for start in range(0, labels.shape[0], chunk_size):
            end = min(start + chunk_size, len(labels))
            loss, accuracy, _ = self.multilayer_loss_and_accuracy_and_softmax(features[start:end], labels[start:end])
            n = end - start
            total_loss += loss * n  # The last chunk can be smaller.
            total_right += accuracy * n
        return total_loss / labels.shape[0], total_right / labels.shape[0]

    def record_history(self, features, labels, val_features, val_labels):
        train_loss, train_acc = self.loss_and_accuracy_in_chunks(features, labels)
        val_loss, val_accuracy = self.loss_and_accuracy_in_chunks(val_features, val_labels)
        self.history.append({"epoch": self.record_epochs, "train_loss": float(train_loss), "train_accuracy": float(train_acc), "val_loss": float(val_loss), "val_acc": float(val_accuracy)})
        return self.history[-1]


if __name__ == "__main__":
    import data_pipeline
    here = Path(__file__).parent
    assets = here / "assets"
    dataset = "cifar"

    if dataset == "mnist":
        prepared = data_pipeline.prepare_mnist_for_cnn(assets, val_ratio = 0.1, seed = 2)
    else:
        prepared = data_pipeline.prepare_cifar10_arrays(data_pipeline.load_cifar10(assets / "cifar-10-batches-py"), val_ratio = 0.1, seed = 3)

    x_train, y_train = prepared["x_train"], prepared["y_train"]
    x_val, y_val = prepared["x_val"], prepared["y_val"]

    save_folder = here / "saved_parameter" / dataset
    save_folder.mkdir(parents = True, exist_ok = True)
    save_paths = (save_folder / "weights.npz", save_folder / "bias.npz", save_folder / "config.json",
                  save_folder / "conv.npz", save_folder / "conv_config.json")

    net = CNN(num_classes = 10)
    net.network_init([8, 16], [64], input_shape = prepared["image_shape"])
    net.parameter_init(seed = 1)
    net.train_minibatch(20, x_train, y_train, x_val, y_val, batch_size = 64, learning_rate_local = 0.05,
                        save_paths = save_paths, print_batch_every = 10)

    test_loss, test_acc = net.loss_and_accuracy_in_chunks(prepared["x_test"][:1000], prepared["y_test"][:1000])
    print(dataset, "test (1000 images) loss:", float(test_loss), "acc:", float(test_acc))
