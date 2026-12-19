import numpy as np
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

import mlp
import data_pipeline
from CNN_class import CNN
from standard_train import demo_save_paths


DATASET = "cifar"  # "mnist" or "cifar"
CELL = 56

LABEL_NAMES = {
    "mnist": [str(i) for i in range(10)],
    "cifar": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
}


def predict_in_chunks(net, features, chunk_size = 1000):
    guesses = []
    for start in range(0, features.shape[0], chunk_size):
        guesses.append(net.predict_softmax(features[start : start + chunk_size]).argmax(axis = 1))
    return np.concatenate(guesses)


def confusion_matrix(labels, guesses, num_classes):
    # add.at counts repeated pairs in the same batch.
    matrix = np.zeros((num_classes, num_classes), dtype = int)
    np.add.at(matrix, (labels, guesses), 1)
    return matrix


def draw_confusion_matrix(matrix, names, title, path, cell):
    try:
        font = ImageFont.truetype("arial.ttf", 13)
        title_font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = title_font = ImageFont.load_default()

    n = len(names)
    left, top = 110, 120
    canvas = Image.new("RGB", (left + n * cell + 20, top + n * cell + 50), "white")
    pen = ImageDraw.Draw(canvas)
    pen.text((10, 10), title, fill = "black", font = title_font)
    pen.text((left, top - 22), "guess ->", fill = "gray", font = font)
    pen.text((10, top + n * cell + 10), "rows: true class.  each row sums to that class's test images", fill = "gray", font = font)

    row_share = matrix / matrix.sum(axis = 1, keepdims = True)
    for i in range(n):
        pen.text((10, top + i * cell + cell // 2 - 7), names[i], fill = "black", font = font)
        pen.text((left + i * cell + 3, top - 44 + (i % 2) * 14), names[i][:8], fill = "black", font = font)
        for j in range(n):
            share = row_share[i, j]
            strength = min(1.0, share * (1 if i == j else 4))  # Scale up off-diagonal entries so small counts are visible.
            if i == j:
                color = (int(255 - 200 * strength), int(255 - 80 * strength), int(255 - 200 * strength))
            else:
                color = (255, int(255 - 200 * strength), int(255 - 200 * strength))
            x, y = left + j * cell, top + i * cell
            pen.rectangle((x, y, x + cell - 1, y + cell - 1), fill = color, outline = (220, 220, 220))
            pen.text((x + 6, y + cell // 2 - 7), str(matrix[i, j]), fill = "black", font = font)

    canvas.save(path)


if __name__ == "__main__":
    here = Path(__file__).parent
    assets = here / "assets"
    net_folder = here / "demo parameter" / DATASET
    names = LABEL_NAMES[DATASET]

    with open(net_folder / "data_split.json", "r", encoding = "utf-8") as file:
        split = json.load(file)
    print("loading", DATASET, "...")
    if DATASET == "mnist":
        prepared = data_pipeline.prepare_mnist_for_cnn(assets, val_ratio = split["val_ratio"], seed = split["seed"])
    else:
        prepared = data_pipeline.prepare_cifar10_arrays(data_pipeline.load_cifar10(assets / "cifar-10-batches-py"), val_ratio = split["val_ratio"], seed = split["seed"])

    net = CNN()
    net.parameter_load(*demo_save_paths(net_folder))
    mean, std = mlp.normalization_load(net_folder / "normalization.npz")
    if not (np.allclose(mean, prepared["mean"]) and np.allclose(std, prepared["std"])):
        raise ValueError("mean/std don't match the saved normalization.npz, data split is different from training")

    print("guessing", prepared["y_test"].shape[0], "test images ...")
    labels = prepared["y_test"].astype(int)
    guesses = predict_in_chunks(net, prepared["x_test"])
    matrix = confusion_matrix(labels, guesses, len(names))

    accuracy = np.trace(matrix) / matrix.sum()
    print("\ntest accuracy: %.2f%%  (%d / %d)\n" % (accuracy * 100, np.trace(matrix), matrix.sum()))
    print("true \\ guess " + "".join("%6s" % name[:5] for name in names))
    for i in range(len(names)):
        print("%-12s " % names[i] + "".join("%6d" % v for v in matrix[i]))

    class_accuracy = np.diag(matrix) / matrix.sum(axis = 1)
    print("\nper class accuracy:")
    for i in np.argsort(class_accuracy):
        print("  %-10s %.1f%%" % (names[i], class_accuracy[i] * 100))

    off = matrix.copy()
    np.fill_diagonal(off, 0)
    print("\nmost common mistakes (true -> guess):")
    top_mistakes = []
    for flat in np.argsort(off, axis = None)[::-1][:5]:
        i, j = divmod(int(flat), len(names))
        top_mistakes.append({"true": names[i], "guess": names[j], "count": int(off[i, j])})
        print("  %-10s -> %-10s %d" % (names[i], names[j], off[i, j]))

    with open(net_folder / "confusion_matrix.json", "w", encoding = "utf-8") as file:
        json.dump({
            "dataset": DATASET,
            "label_names": names,
            "test_accuracy": float(accuracy),
            "matrix (rows true, columns guess)": matrix.tolist(),
            "per_class_accuracy": {names[i]: float(class_accuracy[i]) for i in range(len(names))},
            "top_mistakes": top_mistakes,
        }, file, indent = 2)
    draw_confusion_matrix(matrix, names, "%s CNN, test set, accuracy %.2f%%" % (DATASET, accuracy * 100), net_folder / "confusion_matrix.png", CELL)
    print("\nsaved:", net_folder / "confusion_matrix.json", "and confusion_matrix.png")
