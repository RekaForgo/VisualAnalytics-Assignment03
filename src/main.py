import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPool2D, Activation,
                                     Flatten, Dense, Dropout, BatchNormalization)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.optimizers import SGD

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def parse_args():
    ap = argparse.ArgumentParser(description="Lego brick classification with CNNs")
    ap.add_argument("-d", "--data_dir", default=os.path.join("in", "lego"),
                    help="path to lego data root folder")
    ap.add_argument("-t", "--image_type", choices=["cropped", "base"], default="cropped",
                    help="which image variant to use")
    ap.add_argument("-o", "--out_dir", default="out",
                    help="path to output folder")
    ap.add_argument("-e", "--epochs", type=int, default=10,
                    help="number of training epochs")
    ap.add_argument("-b", "--batch_size", type=int, default=32,
                    help="batch size for training")
    ap.add_argument("-s", "--img_size", type=int, default=224,
                    help="image resize dimension")
    ap.add_argument("--mode", choices=["both", "cnn", "vgg16"], default="both",
                    help="which model(s) to train")
    ap.add_argument("--augment", action="store_true",
                    help="use data augmentation during training")
    ap.add_argument("--lr", type=float, default=0.005,
                    help="learning rate for SGD optimizer")
    return ap.parse_args()


def load_data(data_dir, img_size, batch_size):
    """Load images from directory"""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="int"
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="int"
    )
    label_names = train_ds.class_names #set labels

    X_train, y_train = [], []
    for images, labels in train_ds:
        X_train.append(images.numpy())
        y_train.append(labels.numpy())
    X_train = np.concatenate(X_train)
    y_train = np.concatenate(y_train)

    X_test, y_test = [], []
    for images, labels in val_ds:
        X_test.append(images.numpy())
        y_test.append(labels.numpy())
    X_test = np.concatenate(X_test)
    y_test = np.concatenate(y_test)

    #normalize
    X_train = X_train / 255.0
    X_test = X_test / 255.0

    #binarize labels
    lb = LabelBinarizer()
    y_train_bin = lb.fit_transform(y_train)
    y_test_bin = lb.transform(y_test)

    return X_train, X_test, y_train_bin, y_test_bin, label_names


def plot_history(H, epochs, out_path):
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(np.arange(0, epochs), H.history["loss"], label="train_loss")
    plt.plot(np.arange(0, epochs), H.history["val_loss"], label="val_loss", linestyle=":")
    plt.title("Loss curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(np.arange(0, epochs), H.history["accuracy"], label="train_acc")
    plt.plot(np.arange(0, epochs), H.history["val_accuracy"], label="val_acc", linestyle=":")
    plt.title("Accuracy curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.legend()
    plt.savefig(out_path, dpi=150)
    print(f"Learning curves saved to {out_path}")
    plt.close()


def build_cnn(img_size, num_classes):
    """CNN"""
    model = Sequential()
    model.add(Input(shape=(img_size, img_size, 3)))

    model.add(Conv2D(32, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool2D(pool_size=(2, 2)))

    model.add(Conv2D(64, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool2D(pool_size=(2, 2)))

    model.add(Conv2D(128, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool2D(pool_size=(2, 2)))

    model.add(Flatten())
    model.add(Dense(256))
    model.add(Activation("relu"))
    model.add(Dropout(0.3))

    model.add(Dense(num_classes))
    model.add(Activation("softmax"))

    return model


def build_vgg16(img_size, num_classes):
    """VGG16 as feature extractor with new classifier head"""
    base = VGG16(include_top=False,
                 pooling="avg",
                 input_shape=(img_size, img_size, 3))

    for layer in base.layers:
        layer.trainable = False

    class1 = Dense(128, activation="relu")(base.output)
    bn = BatchNormalization()(class1)
    output = Dense(num_classes, activation="softmax")(bn)

    model = Model(inputs=base.inputs, outputs=output)
    return model


def train_and_evaluate(model, X_train, X_test, y_train, y_test,
                       label_names, epochs, batch_size, name, out_dir,
                       lr=0.001, augment=False):
    optimizer = SGD(learning_rate=lr)
    model.compile(optimizer=optimizer,
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

    if augment:
        datagen = ImageDataGenerator(horizontal_flip=True,
                                     rotation_range=10)
        datagen.fit(X_train)
        H = model.fit(datagen.flow(X_train, y_train, batch_size=batch_size),
                      validation_data=(X_test, y_test),
                      epochs=epochs,
                      verbose=1)
    else:
        H = model.fit(X_train, y_train,
                      validation_data=(X_test, y_test),
                      shuffle=True,
                      epochs=epochs,
                      batch_size=batch_size,
                      verbose=1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_history(H, epochs, os.path.join(out_dir, f"{name}_history_{timestamp}.png"))

    predictions = model.predict(X_test, batch_size=batch_size)
    report = classification_report(y_test.argmax(axis=1),
                                   predictions.argmax(axis=1),
                                   target_names=label_names)
    print(report)

    report_path = os.path.join(out_dir, f"{name}_report_{timestamp}.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Classification report saved to {report_path}")


def main():
    args = parse_args()

    #create subfolder based on run settings
    aug_tag = "aug" if args.augment else "noaug"
    run_name = f"{args.image_type}_{args.img_size}px_{args.epochs}e_lr{args.lr}_{aug_tag}"
    out_path = os.path.join(args.out_dir, run_name)
    os.makedirs(out_path, exist_ok=True)

    data_path = os.path.join(args.data_dir, args.image_type)
    print(f"Loading data from {data_path}...")
    X_train, X_test, y_train, y_test, label_names = load_data(
        data_path, args.img_size, args.batch_size
    )
    num_classes = len(label_names)
    print(f"Found {num_classes} classes: {label_names}")
    print(f"Saving results to {out_path}")

    if args.mode in ("both", "cnn"):
        print("Training CNN classifier...")
        cnn = build_cnn(args.img_size, num_classes)
        train_and_evaluate(cnn, X_train, X_test, y_train, y_test,
                           label_names, args.epochs, args.batch_size,
                           "cnn", out_path,
                           lr=args.lr, augment=args.augment)
        del cnn
        tf.keras.backend.clear_session()

    if args.mode in ("both", "vgg16"):
        print("Training VGG16 transfer learning classifier...")
        vgg = build_vgg16(args.img_size, num_classes)
        train_and_evaluate(vgg, X_train, X_test, y_train, y_test,
                           label_names, args.epochs, args.batch_size,
                           "vgg16", out_path,
                           lr=args.lr, augment=args.augment)


if __name__ == "__main__":
    main()