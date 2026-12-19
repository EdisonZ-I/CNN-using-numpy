import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

import mlp
import data_pipeline
from CNN_class import CNN
from standard_train import demo_save_paths


EXPORT_COUNT = 40
EXPORT_SEED = 0
COLUMNS = 8
SCALE = 4

# Same order as batches.meta.
LABEL_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def export_cifar_png(cifar_folder, png_folder, count, seed):
    raw_data = data_pipeline.load_cifar10(cifar_folder)
    if raw_data["label_names"] != LABEL_NAMES:
        raise ValueError("label names in batches.meta do not match LABEL_NAMES")
    rng = np.random.default_rng(seed)
    picked = rng.choice(raw_data["test_images"].shape[0], size = count, replace = False)

    png_folder.mkdir(exist_ok = True)
    for i in picked:
        image = raw_data["test_images"][i].transpose(1, 2, 0)
        label = LABEL_NAMES[raw_data["test_labels"][i]]
        Image.fromarray(image).save(png_folder / f"{i:05d}_{label}.png")


def to_cifar_array(picture):
    picture = picture.convert("RGB")
    if picture.size != (32, 32):
        # Crop before resizing to keep the aspect ratio.
        w, h = picture.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        picture = picture.crop((left, top, left + side, top + side)).resize((32, 32), resample = Image.Resampling.LANCZOS)
    return np.array(picture).transpose(2, 0, 1)


def load_png_folder(png_folder):
    """Read the optional label from the filename, e.g. 00042_cat.png."""
    paths = sorted(p for p in png_folder.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"])
    images, names, labels = [], [], []
    for path in paths:
        with Image.open(path) as picture:
            images.append(to_cifar_array(picture))
        names.append(path.name)
        label_text = path.stem.split("_")[-1]
        labels.append(LABEL_NAMES.index(label_text) if label_text in LABEL_NAMES else None)
    return np.array(images), names, labels


def draw_result(images, softmax, labels, result_path, columns, scale):
    try: font = ImageFont.truetype("arial.ttf", 14)
    except OSError: font = ImageFont.load_default()

    side = 32 * scale
    frame, text_height, gap = 4, 40, 10
    tile_w, tile_h = side + 2 * frame, side + 2 * frame + text_height
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * (tile_w + gap) + gap, rows * (tile_h + gap) + gap), "white")
    pen = ImageDraw.Draw(canvas)

    right_count, checked_count = 0, 0
    for i in range(len(images)):
        x = gap + (i % columns) * (tile_w + gap)
        y = gap + (i // columns) * (tile_h + gap)
        guess = int(softmax[i].argmax())

        if labels[i] is None:
            color = (150, 150, 150)
        else:
            checked_count += 1
            right_count += guess == labels[i]
            color = (40, 170, 40) if guess == labels[i] else (220, 40, 40)

        pen.rectangle((x, y, x + tile_w - 1, y + side + 2 * frame - 1), fill = color)
        picture = Image.fromarray(images[i].transpose(1, 2, 0)).resize((side, side), resample = Image.Resampling.NEAREST)
        canvas.paste(picture, (x + frame, y + frame))
        pen.text((x, y + side + 2 * frame + 2), "%s %.0f%%" % (LABEL_NAMES[guess], softmax[i][guess] * 100), fill = color, font = font)
        pen.text((x, y + side + 2 * frame + 20), "true: " + (LABEL_NAMES[labels[i]] if labels[i] is not None else "?"), fill = "black", font = font)

    canvas.save(result_path)
    return right_count, checked_count


if __name__ == "__main__":
    here = Path(__file__).parent
    png_folder = here / "cifar_png"
    result_path = here / "cifar_png_result.png"
    net_folder = here / "demo parameter" / "cifar"

    if not png_folder.exists() or not any(png_folder.iterdir()):
        print("exporting", EXPORT_COUNT, "test images to", png_folder)
        export_cifar_png(here / "assets" / "cifar-10-batches-py", png_folder, EXPORT_COUNT, EXPORT_SEED)

    images, names, labels = load_png_folder(png_folder)
    net = CNN()
    net.parameter_load(*demo_save_paths(net_folder))
    mean, std = mlp.normalization_load(net_folder / "normalization.npz")
    softmax = net.predict_softmax(data_pipeline.normalize_cifar_images(images, mean, std))

    for name, prob in zip(names, softmax):
        print("%-22s guess: %-10s %.0f%%" % (name, LABEL_NAMES[prob.argmax()], prob.max() * 100))

    right_count, checked_count = draw_result(images, softmax, labels, result_path, COLUMNS, SCALE)
    if checked_count > 0:
        print("right: %d / %d" % (right_count, checked_count))
    print("result picture:", result_path)
