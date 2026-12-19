import numpy as np
from pathlib import Path
import pickle

import mlp


def prepare_mnist_for_cnn(assets, val_ratio, seed):
    """MNIST uses the same per-pixel normalization as the MLP."""
    assets = Path(assets)
    raw_data = mlp.load_mnist_gz(assets / "train-images-idx3-ubyte.gz", assets / "train-labels-idx1-ubyte.gz",
                                 assets / "t10k-images-idx3-ubyte.gz", assets / "t10k-labels-idx1-ubyte.gz")
    prepared = mlp.prepare_mnist_arrays(raw_data, val_ratio, seed)
    if prepared is None: return None

    for key in ["x_train", "x_val", "x_test"]:
        prepared[key] = mnist_to_cnn_shape(prepared[key])
    prepared["image_shape"] = (1, 28, 28)
    return prepared


def mnist_to_cnn_shape(flatten):
    return flatten.reshape(-1, 1, 28, 28)


def load_cifar10(folder):
    folder = Path(folder)

    def read_batch(path):
        # Each row stores the entire red plane, then green, then blue.
        with open(path, "rb") as file:
            data = pickle.load(file, encoding = "bytes")
        images = data[b"data"].reshape(-1, 3, 32, 32)
        labels = np.array(data[b"labels"], dtype = np.uint8)
        return images, labels

    train = [read_batch(folder / f"data_batch_{i}") for i in range(1, 6)]
    train_images = np.concatenate([images for images, labels in train])
    train_labels = np.concatenate([labels for images, labels in train])
    test_images, test_labels = read_batch(folder / "test_batch")

    with open(folder / "batches.meta", "rb") as file:
        label_names = [name.decode() for name in pickle.load(file, encoding = "bytes")[b"label_names"]]

    raw_data = {"train_images": train_images, "train_labels": train_labels, "test_images": test_images, "test_labels": test_labels, "label_names": label_names}
    return raw_data


def prepare_cifar10_arrays(raw_data, val_ratio, seed):
    """Compute one mean and standard deviation per channel on the training split."""
    train_images, train_labels = raw_data["train_images"], raw_data["train_labels"]
    test_images, test_labels = raw_data["test_images"], raw_data["test_labels"]
    for images, labels in [(train_images, train_labels), (test_images, test_labels)]:
        if images.ndim != 4 or labels.shape != (len(images),):
            print("Unexpected image and label shapes:", images.shape, labels.shape)
            return None
    if train_images.shape[1:] != test_images.shape[1:]:
        print("image sizes do not match")
        return None
    if not 0 < val_ratio < 1:
        print("invalid val_ratio")
        return None

    rng = np.random.default_rng(seed)
    val_count = int(len(train_images) * val_ratio)
    order = rng.permutation(len(train_images))
    val, train = order[:val_count], order[val_count:]
    x_train = train_images[train].astype(np.float32) / 255.0

    # (1, 3, 1, 1) broadcasts over the batch and spatial axes.
    record_mean = x_train.mean(axis = (0, 2, 3), keepdims = True)
    record_std = x_train.std(axis = (0, 2, 3), keepdims = True)
    record_std[record_std == 0] = 1

    return {
        "x_train": (x_train - record_mean) / record_std,
        "y_train": train_labels[train],
        "x_val": normalize_cifar_images(train_images[val], record_mean, record_std),
        "y_val": train_labels[val],
        "x_test": normalize_cifar_images(test_images, record_mean, record_std),
        "y_test": test_labels,
        "mean": record_mean,
        "std": record_std,
        "image_shape": tuple(train_images.shape[1:]),
        "label_names": raw_data["label_names"],
    }


def normalize_cifar_images(images, mean, std):
    return (images.astype(np.float32) / 255.0 - mean) / std


if __name__ == "__main__":
    here = Path(__file__).parent
    assets = here / "assets"

    mnist = prepare_mnist_for_cnn(assets, val_ratio = 0.1, seed = 2)
    print("MNIST:", {key: mnist[key].shape for key in ["x_train", "y_train", "x_val", "x_test", "mean"]})

    cifar = prepare_cifar10_arrays(load_cifar10(assets / "cifar-10-batches-py"), val_ratio = 0.1, seed = 2)
    print("CIFAR:", {key: cifar[key].shape for key in ["x_train", "y_train", "x_val", "x_test", "mean"]})
    print("CIFAR train per channel mean / std after normalize:", cifar["x_train"].mean(axis = (0, 2, 3)), cifar["x_train"].std(axis = (0, 2, 3)))
