import numpy as np
from pathlib import Path
import gzip
import json
import time

''' generalize and packed into class Network train_two_layer_network
def train_two_layer_network(features, labels, hidden_size, num_classes, epochs, learning_rate, seed):
    #init
    rng = np.random.default_rng(seed)
    weight1 = rng.normal(loc = 0, scale = 0.5, size=(features.shape[1],hidden_size))
    bias1 = np.zeros((hidden_size, ))

    weight2 = rng.normal(loc = 0, scale = 0.5, size=(hidden_size, num_classes))
    bias2 = np.zeros((num_classes, ))

    history =[]

    for epoch in range(epochs):
        loss, accuracy, gradients = two_layer_loss_and_gradients(features, labels, weight1, bias1, weight2, bias2)
        weight1 -= gradients["weight1"] * learning_rate
        bias1 -= gradients["bias1"] * learning_rate
        weight2 -= gradients["weight2"] * learning_rate
        bias2 -= gradients["bias2"] * learning_rate
        loss, accuracy, gradients = two_layer_loss_and_gradients(features, labels, weight1, bias1, weight2, bias2)
        history.append({"epoch": epoch+1, "loss": loss, "accuracy": accuracy})
        if epoch == 0 or epoch%100 == 99: print(history[-1])
    parameter = {"weight1": weight1, "bias1": bias1, "weight2": weight2, "bias2": bias2}

    return parameter, history
'''


def safe_softmax(logits):
    # subtract row max first so exp() doesn't blow up
    soft = logits.copy()
    soft = soft - soft.max(axis=1, keepdims = True)
    soft = np.exp(soft)
    return soft / soft.sum(axis=1, keepdims = True)

def loss_and_accuracy(softmax, labels):
    pred = softmax.argmax(axis = 1)
    right_prob = np.clip(softmax[np.arange(labels.shape[0]), labels], 1e-300, 1)  # avoid log(0)
    return -np.log( right_prob ).mean(), (pred == labels).sum() / labels.shape[0]


def load_mnist_gz(train_x_path, train_y_path, test_x_path, test_y_path):
    # read the 4 mnist .gz files, skip headers, return raw uint8 arrays
    # images -> (N, 28, 28), labels -> (N,)

    with gzip.open(train_x_path, "rb") as data:
        data.read(16)   #images file 16 byte header
        train_images = np.frombuffer(data.read(), dtype=np.uint8)
        train_images = train_images.reshape(-1, 28, 28)
    with gzip.open(train_y_path, "rb") as data:
        data.read(8)    #labels file 8 byte header
        train_labels = np.frombuffer(data.read(), dtype=np.uint8)

    with gzip.open(test_x_path, "rb") as data:
        data.read(16)
        test_images = np.frombuffer(data.read(), dtype=np.uint8)
        test_images = test_images.reshape(-1, 28, 28)
    with gzip.open(test_y_path, "rb") as data:
        data.read(8)
        test_labels = np.frombuffer(data.read(), dtype=np.uint8)

    raw_data = {"train_images": train_images, "train_labels": train_labels, "test_images": test_images, "test_labels": test_labels}
    return raw_data


def prepare_mnist_arrays(raw_data, val_ratio, seed):
    """
    check shapes -> flatten to (N, 784) and scale to 0~1 -> shuffle -> split off val set
    -> normalize everything with train's mean/std.

    input:
    raw_data: dic {"train_images": train_images, "train_labels": train_labels, "test_images": test_images, "test_labels": test_labels}
    val_ratio: flt between 0 to 1
    seed: should remain unchanged for all train on one network

    returns a dict (see `prepared` below), or None if any check fails
    """

    train_images, train_labels, test_images, test_labels = raw_data["train_images"], raw_data["train_labels"], raw_data["test_images"], raw_data["test_labels"]
    Fail = False     #check format
    if train_images.ndim != 3:
        print("train images is of", train_images.ndim, "axis, not 3!" )
        Fail = True
    if train_labels.ndim != 1:
        print("train labels is of", train_labels.ndim, "axis, not 1!" )
        Fail = True
    if test_images.ndim != 3:
        print("test images is of", test_images.ndim, "axis, not 3!" )
        Fail = True
    if test_labels.ndim != 1:
        print("test labels is of", test_labels.ndim, "axis, not 1!" )
        Fail = True
    if train_images.shape[1:] != test_images.shape[1:]:
        print("image sizes do not match!")
        Fail = True
    if train_images.shape[0] != train_labels.shape[0] or test_images.shape[0] != test_labels.shape[0]:
        print("images# and labels# do not match, image-lable:", train_images.shape[0], train_labels.shape[0], test_images.shape[0], test_labels.shape[0])
        Fail = True
    if val_ratio <= 0 or val_ratio >= 1:
        print("invalid val_ratio")
        Fail = True
    if Fail: return None

    #flatten and shuffle
    flatten_train, flatten_test = train_images.reshape(train_images.shape[0], -1) / 255.0, test_images.reshape(test_images.shape[0], -1) / 255.0
    rng = np.random.default_rng(seed)
    val_count = int(train_images.shape[0] * val_ratio)
    shuffled_order = rng.permutation(train_images.shape[0])

    shuffled_flatten_train = flatten_train[shuffled_order]
    shuffled_train_labels =  train_labels[shuffled_order]

    x_val, x_train = shuffled_flatten_train[:val_count, :], shuffled_flatten_train[val_count:, :]
    y_val, y_train = shuffled_train_labels[:val_count], shuffled_train_labels[val_count:]


    # mean/std per pixel, from train only. std=0 pixels (always blank) -> 1 to avoid /0
    record_mean = x_train.mean(axis = 0)
    record_std = np.std(x_train, axis = 0)
    record_std[record_std == 0] = 1

    image_shape = tuple(train_images.shape[1:])

    x_train, x_val, flatten_test = x_train-record_mean, x_val-record_mean, flatten_test-record_mean
    x_train, x_val, flatten_test = x_train/record_std, x_val/record_std, flatten_test/record_std

    prepared = {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": flatten_test,
        "y_test": test_labels,
        "mean": record_mean,
        "std": record_std,
        "image_shape": image_shape,
    }
    return prepared


def normalization_save(norm_path, prepared):
    np.savez(norm_path, mean = prepared["mean"], std = prepared["std"])

def normalization_load(norm_path):
    with np.load(norm_path, allow_pickle=False) as data:
        return data["mean"], data["std"]

def normalize_images(images, mean, std):
    # raw uint8 images (N, 28, 28) -> (N, 784) features, same steps as prepare_mnist_arrays
    flatten = images.reshape(images.shape[0], -1) / 255.0
    return (flatten - mean) / std


def two_layer_loss_and_gradients(features, labels, w1, b1, w2, b2):
    # forward: x -> linear -> ReLU -> linear -> softmax
    hidden_linear = features @ w1 + b1
    hidden = np.maximum(hidden_linear, 0)
    logits = hidden @ w2 + b2
    softmax = safe_softmax(logits)
    loss, accuracy = loss_and_accuracy(softmax, labels)


    # backward. softmax + cross entropy grad is just (softmax - one_hot) / N
    logits_gradient = softmax.copy()
    logits_gradient[np.arange(labels.shape[0]),labels] -= 1
    logits_gradient /= labels.shape[0]

    Weight2_gradient = hidden.T @ logits_gradient

    bias2_gradient = logits_gradient.sum(axis = 0)

    # push grad back through w2, then ReLU only lets it through where input was > 0
    hidden_gradient = logits_gradient @ w2.T
    hidden_linear_gradient = hidden_gradient * ( hidden_linear >0 )

    weight1_gradient = features.T @ hidden_linear_gradient
    bias1_gradient = hidden_linear_gradient.sum(axis=0)

    gradient = {"weight1": weight1_gradient, "bias1": bias1_gradient, "weight2": Weight2_gradient, "bias2": bias2_gradient}

    return loss, accuracy, gradient


def one_layer_logits(features, w, b): # input features might be hidden
    return features @ w + b

def ReLU(hidden_linear: np.array):
    return np.maximum(hidden_linear, 0)

def one_layer_gradient(hidden_linear_gradient, last_hidden, w, to_feature = False):

    w_gradient = last_hidden.T @ hidden_linear_gradient
    b_gradient = hidden_linear_gradient.sum(axis=0)
    if not to_feature:
        # Boolean indexing flattens the result. Multiply by the mask to keep the batch shape.
        last_hidden_gradient = hidden_linear_gradient @ w.T
        last_hidden_linear_gradient = last_hidden_gradient * (last_hidden > 0)
    else:
        last_hidden_linear_gradient = None


    gradient = {"w_gradient": w_gradient, "b_gradient": b_gradient, "last_hidden_linear_gradient": last_hidden_linear_gradient}
    return gradient


class NetWork:
    """Fully connected layers with ReLU on each hidden layer."""

    def __init__(self, num_classes=10):
        self.num_classes = num_classes
        self.history = []          # list of dicts, one per recorded epoch
        self.record_epochs = 0     # total epochs trained so far (kept across save/load)

    def network_init(self, hidden_size_list = [256, ]):
        """
        initialize a new network with hidden_size_list
        e.g. [256, 128] -> 784 -> 256 -> 128 -> 10
        """
        if len(hidden_size_list) == 0:   # forward/backward always assume at least one hidden layer
            raise ValueError("need at least one hidden layer")
        self.layer_size_list = hidden_size_list + [self.num_classes]
        self.num_layer = len(hidden_size_list) + 1         #int N layer needs N-1 hidden
        self.hidden_linear_list = [None] * (self.num_layer - 1)
        self.hidden_list = [None] *(self.num_layer - 1)

    def parameter_init(self, features, seed = 0):
        """
        random weights, zero biases.
        allow two types of features: np.array or int == array.shape[1].
        features only used for first weight. num_class used for the last weight
        function only used for first training. If want to inherit parameter, don't use this function.
        """

        if isinstance(features, np.ndarray):
            first_axis = features.shape[1]
        elif isinstance(features, (int, np.integer)):   # np.integer so np.int64 etc. also work
            first_axis = features
        else:
            raise TypeError("features should be np.ndarray or int")  # don't need copy(), but for safty

        weights_list = [None] * self.num_layer
        bias_list = [None] * self.num_layer
        rng = np.random.default_rng(seed)

        # first layer: input size -> first hidden size
        weights_list[0] = rng.normal(   loc = 0, scale = np.sqrt(2 / first_axis), size=(first_axis, self.layer_size_list[0])   )  #np.sqrt(2 / features.shape[1]) is more stable
        bias_list[0] = np.zeros((self.layer_size_list[0], ))

        # the rest: size[i-1] -> size[i]
        for i in range(1, self.num_layer):
            rng = np.random.default_rng(seed + i)
            weights_list[i] = rng.normal(   loc = 0, scale = np.sqrt(2 / self.layer_size_list[i - 1]), size=(self.layer_size_list[i - 1], self.layer_size_list[i])   )
            bias_list[i] = np.zeros(  (self.layer_size_list[i], )  )

        self.weights_list = weights_list
        self.bias_list = bias_list

        self.history = []
        self.record_epochs = 0

    def parameter_load(self, w_path, b_path, config_path):
        """
        load parameter from file (replaces network_init + parameter_init)
        input:
            weight file path (file in npz)
            bias file path (file in npz)
            config file path (file in json)
        """
        # np.savez stores arrays as arr_0, arr_1, ... so read them back in order
        with np.load(w_path, allow_pickle=False) as data:
            self.weights_list = [
                data[f"arr_{i}"]
                for i in range(len(data.files))
            ]
        with np.load(b_path, allow_pickle=False) as data:
            self.bias_list = [
                data[f"arr_{i}"]
                for i in range(len(data.files))
            ]
        # config = [layer_size_list, record_epochs]
        with open(config_path, "r", encoding= "utf-8") as file:
            data = json.load(file)
            self.layer_size_list, self.record_epochs = data

        # check files match each other, so a mixed-up file fails here instead of in the middle of a forward pass
        Fail = False
        if not (len(self.weights_list) == len(self.bias_list) == len(self.layer_size_list)):
            print("layer# do not match, weights-bias-config:", len(self.weights_list), len(self.bias_list), len(self.layer_size_list))
            Fail = True
        else:
            for i in range(len(self.layer_size_list)):
                if self.weights_list[i].shape[1] != self.layer_size_list[i] or self.bias_list[i].shape != (self.layer_size_list[i], ):
                    print("layer", i, "shape do not match config:", self.weights_list[i].shape, self.bias_list[i].shape, self.layer_size_list[i])
                    Fail = True
                if i > 0 and self.weights_list[i].shape[0] != self.layer_size_list[i - 1]:
                    print("layer", i, "input size do not match last layer:", self.weights_list[i].shape[0], self.layer_size_list[i - 1])
                    Fail = True
        if Fail: raise ValueError("saved parameter files do not match")

        # rebuild the stuff network_init would have made
        self.num_classes = self.layer_size_list[-1]
        self.num_layer = len(self.layer_size_list)
        self.hidden_linear_list = [None] * (self.num_layer - 1)
        self.hidden_list = [None] *(self.num_layer - 1)
        self.history = []

    def parameter_save(self, w_path, b_path, config_path):
        # weights / biases -> npz, layer sizes + epoch count -> json
        np.savez(w_path, *self.weights_list)
        np.savez(b_path, *self.bias_list)
        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(
                (self.layer_size_list, self.record_epochs),
                file,
                ensure_ascii=False,
                indent=2,
            )

    def multilayer_loss_and_accuracy_and_softmax(self, features, labels):
        self.hidden_linear_list = [None] * (self.num_layer - 1)
        self.hidden_list = [None] *(self.num_layer - 1)
        self.hidden_linear_list[0] = one_layer_logits(features, self.weights_list[0], self.bias_list[0])
        self.hidden_list[0] = ReLU(self.hidden_linear_list[0])
        for i in range(1, self.num_layer - 1):
            self.hidden_linear_list[i] = one_layer_logits(self.hidden_list[i-1], self.weights_list[i], self.bias_list[i])
            self.hidden_list[i] = ReLU(self.hidden_linear_list[i])
        logits = one_layer_logits(self.hidden_list[self.num_layer - 2], self.weights_list[self.num_layer - 1], self.bias_list[self.num_layer - 1])
        softmax = safe_softmax(logits)
        loss, accuracy = loss_and_accuracy(softmax, labels)
        return loss, accuracy, softmax

    def predict_softmax(self, features):
        # forward without real labels (for new images). dummy labels only feed the loss, softmax doesn't depend on them
        return self.multilayer_loss_and_accuracy_and_softmax(features, np.zeros(features.shape[0], dtype=int))[2]

    def gradient_and_train(self, softmax, features, labels, learning_rate= 0.05, return_feature_gradient = False):
        # Use the same batch as the last forward pass.
        if self.hidden_list[0] is None or self.hidden_list[0].shape[0] != features.shape[0] or softmax.shape[0] != labels.shape[0]:
            raise ValueError("run multilayer_loss_and_accuracy_and_softmax on the same features right before gradient_and_train")
        self.learning_rate = learning_rate
        # grad at the output: (softmax - one_hot) / N
        logits_gradient = softmax.copy()
        logits_gradient[np.arange(labels.shape[0]), labels] -= 1
        logits_gradient /= labels.shape[0]

        # last layer
        temp_gradient = one_layer_gradient(logits_gradient, self.hidden_list[self.num_layer - 2], self.weights_list[self.num_layer - 1])
        temp_hidden_linear_gradient = temp_gradient["last_hidden_linear_gradient"]
        self.weights_list[self.num_layer - 1] -= temp_gradient["w_gradient"] * self.learning_rate
        self.bias_list[self.num_layer - 1] -= temp_gradient["b_gradient"] * self.learning_rate

        # middle layers, backwards
        for i in range(self.num_layer - 2, 0, -1):
            temp_gradient = one_layer_gradient(temp_hidden_linear_gradient, self.hidden_list[i-1], self.weights_list[i], to_feature = False )

            temp_hidden_linear_gradient = temp_gradient["last_hidden_linear_gradient"]

            self.weights_list[i] -= temp_gradient["w_gradient"] * self.learning_rate
            self.bias_list[i] -= temp_gradient["b_gradient"] * self.learning_rate

        temp_gradient = one_layer_gradient(temp_hidden_linear_gradient, features, self.weights_list[0], to_feature = True)

        # The CNN needs the input gradient before the first weight update.
        feature_gradient = temp_hidden_linear_gradient @ self.weights_list[0].T if return_feature_gradient else None

        temp_hidden_linear_gradient = temp_gradient["last_hidden_linear_gradient"]
        self.weights_list[0] -= temp_gradient["w_gradient"] * self.learning_rate
        self.bias_list[0] -= temp_gradient["b_gradient"] * self.learning_rate

        return feature_gradient

    def train_epochs(self, epochs : int, features, labels, val_features, val_labels, seed = 0, learning_rate_local = 0.05):
        """
        train for `epochs` rounds on the whole train set (full batch, one update per epoch).
        logs to self.history and prints every 100 epochs + last.
        record_epochs keeps the epoch numbers going if you train again later.
        seed is not used anymore (full batch -> shuffling changes nothing), kept so old calls still work.
        """
        if not self.history:
            print(self.record_history(features, labels, val_features, val_labels))
        if epochs <= 0: return

        # forward once before the loop to get softmax for the first update
        softmax = self.multilayer_loss_and_accuracy_and_softmax(features, labels)[2]

        for epoch in range(epochs):
            self.gradient_and_train(softmax, features, labels, learning_rate=learning_rate_local)
            self.record_epochs += 1

            # Run training last so its activations are cached for the next update.
            val_loss, val_accuracy = self.multilayer_loss_and_accuracy_and_softmax(val_features, val_labels)[:2]
            train_loss, train_acc, softmax = self.multilayer_loss_and_accuracy_and_softmax(features, labels)

            self.history.append({"epoch": self.record_epochs, "train_loss": float(train_loss), "train_accuracy": float(train_acc), "val_loss": float(val_loss), "val_acc": float(val_accuracy)})
            if self.record_epochs % 100 == 0 or epoch == epochs - 1:
                print(self.history[-1])

    def record_history(self, features, labels, val_features, val_labels):
        train_loss, train_acc = self.multilayer_loss_and_accuracy_and_softmax(features, labels)[:2]
        val_loss, val_accuracy = self.multilayer_loss_and_accuracy_and_softmax(val_features, val_labels)[:2]
        self.history.append({"epoch": self.record_epochs, "train_loss": float(train_loss), "train_accuracy": float(train_acc), "val_loss": float(val_loss), "val_acc": float(val_accuracy)})
        return self.history[-1]

    def train_minibatch(self, epochs : int, features, labels, val_features, val_labels, batch_size = 128, seed = 0, learning_rate_local = 0.05, print_every = 1,
                        save_paths = None, print_batch_every = 0, record_train_count = None):
        """record_train_count limits the training metrics only. Validation uses the full set."""
        num_samples = labels.shape[0]
        num_batches = (num_samples + batch_size - 1) // batch_size

        record_features, record_labels = features[:record_train_count], labels[:record_train_count]     # [:None] = everything
        if not self.history:
            print(self.record_history(record_features, record_labels, val_features, val_labels))

        for epoch in range(epochs):
            # Resume with the next shuffle.
            rng = np.random.default_rng(seed + self.record_epochs)
            order = rng.permutation(num_samples)
            epoch_start_time = time.time()

            for batch_count, start in enumerate(range(0, num_samples, batch_size), 1):
                batch_index = order[start : start + batch_size]
                batch_features = features[batch_index]
                batch_labels = labels[batch_index]
                batch_loss, batch_acc, softmax = self.multilayer_loss_and_accuracy_and_softmax(batch_features, batch_labels)
                self.gradient_and_train(softmax, batch_features, batch_labels, learning_rate=learning_rate_local)

                if print_batch_every > 0 and (batch_count % print_batch_every == 0 or batch_count == num_batches):
                    used_time = time.time() - epoch_start_time
                    print("  epoch %d  batch %d/%d  batch loss %.4f  batch acc %.3f  %.0fs used, ~%.0fs left in this epoch" % (
                        self.record_epochs + 1, batch_count, num_batches, batch_loss, batch_acc, used_time, used_time / batch_count * (num_batches - batch_count)))

            self.record_epochs += 1
            entry = self.record_history(record_features, record_labels, val_features, val_labels)
            if self.record_epochs % print_every == 0 or epoch == epochs - 1:
                print(entry)
            if save_paths is not None:
                self.parameter_save(*save_paths)


if __name__ == "__main__":
    here = Path(__file__).parent
    train_x_path = here / "assets" / "train-images-idx3-ubyte.gz"
    train_y_path = here / "assets" / "train-labels-idx1-ubyte.gz"
    test_x_path = here / "assets" / "t10k-images-idx3-ubyte.gz"
    test_y_path = here / "assets" / "t10k-labels-idx1-ubyte.gz"
    parameter_weights_path = here / "demo parameter" / "mlp" / "weights_1.npz"
    parameter_bias_path = here / "demo parameter" / "mlp" / "bias_1.npz"
    config_path = here / "demo parameter" / "mlp" / "config.json"
    norm_path = here / "demo parameter" / "mlp" / "normalization.npz"

    raw_data = load_mnist_gz(train_x_path, train_y_path, test_x_path, test_y_path)
    mean, std = normalization_load(norm_path)
    x_test = normalize_images(raw_data["test_images"], mean, std)

    net = NetWork()
    net.parameter_load(parameter_weights_path, parameter_bias_path, config_path)
    loss, acc, _ = net.multilayer_loss_and_accuracy_and_softmax(x_test, raw_data["test_labels"])
    print("saved net, epoch", net.record_epochs, "test loss:", float(loss), "test acc:", float(acc))
