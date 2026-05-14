# Assignment 3 — Lego Brick Classification: CNN vs. VGG16
*by: Réka Forgó, 14/04/2026*

This repository contains the code for Assignment 3 of Visual Analytics (Spring 2026).
 
It trains two image classifiers on the Lego brick dataset to compare a CNN trained from scratch with a transfer-learning model that uses VGG16 as a pretrained feature extractor. The goal is to evaluate whether transfer learning improves classification of Lego brick types based on shape.
 
For each model the script produces:
 
- a classification report with per-class precision, recall, and F1
- a plot of training/validation loss and accuracy across epochs

## Data
The Lego brick image dataset is available on our shared UCloud drive. You can otherwise download it from [Kaggle](https://www.kaggle.com/datasets/pacogarciam3/lego-brick-sorting-image-recognition). The data contains two image variants (`base` and `cropped`) with subfolders per brick class (e.g. `Brick_1x1`). Place the data in the "in" folder, so the path looks like:

```
in/lego/cropped/Brick_1x1/...
in/lego/base/Brick_1x1/...
```
If your data is already downloaded somewhere else (such as the UCloud shared drive), you don't need to move it — pass the location with `--data_dir` (see "Setup and running" below).

## Repository structure
```
.
├── in/
│   └── lego/
├── src/
│   └── main.py
├── out/
├── README.md
├── requirements.txt
└── setup.sh
```

## How to: reproduce the analysis

### 1. Set up virtual environment and install requirements:

```bash
bash setup.sh
source ./venv/bin/activate
```

### 2. Run both models (with default settings, using the cropped images):

```bash
python src/main.py
```
This runs both models (CNN from scratch and VGG16 transfer learning) with default settings (cropped images, 224×224, 10 epochs, SGD with lr=0.005) and writes everything into `out/`.
 
**If the data is not in `in/lego/`, point at it explicitly.** 
On UCloud, for example:
 
```bash
python src/main.py --data_dir /work/DATA_DRIVE/lego
```

### 3. To deactivate the environment after the run:

```bash
deactivate
```


## Methods

Sample outputs (classification reports and learning curve plots) are saved in the `out/` folder, organised into subfolders by run configuration. Each filename also includes a timestamp, so rerunning the script with the same configuration produces a new set of files rather than overwriting the previous run.

The results below were produced using default settings (cropped images, 224×224, 10 epochs, SGD with lr=0.005). These parameters were chosen because 224×224 matches VGG16's pretrained input size and 10 epochs could provides a baseline to evaluate convergence before deciding whether additional training is needed.

## Results

### CNN Classification

**Baseline(with default settings):** The CNN trained from scratch achieved an overall accuracy of **41%** (weighted F1: 0.39). Performance varied widely across classes, for example `Plate_1x2_Grill` was classified well (F1: 0.85) while `Brick_2x2_Slope` was seemingly never correctly identified (F1: 0.00). Several classes showed a strong imbalance between precision and recall, for example `Brick_2x3` had perfect precision but only 5% recall, meaning the model almost never predicted that class. 

The CNN learning curves show that both loss and accuracy are still improving at epoch 10, with training accuracy reaching around 30% and validation accuracy following a similar (but noisier) trajectory. This suggests the model has not converged and would likely benefit from more epochs, though performance may still remain limited given the shallow architecture. 

![`CNN Learning curve, 10 epochs`](out/cropped_224px_10e_lr0.005_noaug/cnn_history_20260414_103737.png)


**20 epochs:** After testing with 20 epochs by using (--epochs 20 argument): the CNN improved to **59%** accuracy (weighted F1: 0.59). This is a big difference, supporting the insight that the previous model had not yet converged. The learning curves show that validation accuracy slightly exceeds training accuracy, which is expected behaviour when using dropout (which is active during training, making the task harder, but is turned off during evaluation) ([stackoverflow](https://stackoverflow.com/questions/45135551/validation-accuracy-is-always-greater-than-training-accuracy-in-keras)). The model is still improving at epoch 20, suggesting it could benefit from even more training time. But even training it for this long took almost an hour.

![`CNN learning curve, 20 epochs`](out/cropped_224px_20e_lr0.005_noaug/cnn_history_20260414_120648.png)


### VGG16 Classification

**Baseline (with default settings):** The VGG16 transfer learning model achieved an overall accuracy of **72%** (weighted F1: 0.72), which is a substantial improvement over the CNN. Several class-level classifications reached F1 scores above 0.6. `Plate_1x1_Round` and `Plate_1x2_Grill` were classified near-perfectly (F1: 0.99 and 0.96). The class on which the model performed worst was `Brick_1x2` (F1: 0.33).

The VGG16 learning curves also show much faster and smoother convergence, reaching approximately 70% validation accuracy by epoch 10. Training and validation curves align closely with only a small gap, indicating that the model generalises well and is likely not overfitting.

![`VGG16 Learning curves on 10 epochs`](out/cropped_224px_10e_lr0.005_noaug/vgg16_history_20260414_111822.png)



**20 epochs:** Testing on 20 epochs resulted in a smaller improvement for VGG16, reaching **78%** accuracy (weighted F1: 0.77). This is also smaller than the CNN's jump (41% -> 59% vs 72% -> 78%). Most likely, the model with VGG16 had already largely converged by epoch 10. The learning curves remain smooth with a small gap between training and validation, indicating the model generalises well even with additional training. By the end of the 20th epoch we can see the accuracy curve drop on the validation set, so around this epoch is where the model begins to show signs of overfitting the training data.

![`VGG16 Learning Curve, 20 epochs`](out/cropped_224px_20e_lr0.005_noaug/vgg16_history_20260414_132329.png)


## Summary of Key Points

The VGG16 transfer learning model clearly outperforms the CNN trained from scratch, improving accuracy from 41% to 72% and macro F1 from 0.38 to 0.71. We can see the value of transfer learning for this task: the features learned by VGG16 on ImageNet transfer well to distinguishing Lego brick types, even though ImageNet does not contain Lego images. In this case we are removing VGG16's original classification head and training a new one on our dataset. 

The CNN struggles on 10 (even 20) epochs. The relatively small dataset and shallow architecture are not enough for it to learn comparably useful feature representations. The learning curves also confirm this assumption.

*Extra testing*
I also tried running the code with data augmentation, which did not improve either model when run only on 10 epochs. The CNN dropped from 41% to 36%, and VGG16 dropped slightly from 72% to 70%. In both cases the models were not overfitting to begin with, so the added regularisation from augmentation was not beneficial. The CNN was already underfitting and augmentation slowed its convergence further. On the VGG16 model the augmentation could also not show considerable effect in this small epoch size.

## Limitations and Possible Improvements

- The VGG16 convolutional layers are all frozen and potentially unfreezing the later ones for fine-tuning could improve performance. But this comes at the cost of longer training time, and also risks overfitting the model on the data.

- The default image size of 224×224 matches VGG16's expected input, but requires more memory. If running on limited hardware, `--img_size` can be reduced at the cost of transfer learning effectiveness.

- The models could be compared on more epochs and together with augmentation to lower the risk of overfitting, for example on 20-30 epochs.


// Comments:

For testing the code, multiple possible arguments were enabled. These don't need to be changed for running the assignment, only if you want to experiment with getting different results.

| Argument       | Description                                      | Default     |
|----------------|--------------------------------------------------|-------------|
| `--image_type` | Image variant: `cropped` or `base`               | `cropped`   |
| `--out_dir`    | Path for output files                            | `out`       |
| `--epochs`     | Number of training epochs                        | `10`        |
| `--batch_size` | Batch size for training                          | `32`        |
| `--img_size`   | Image resize dimension (pixels)                  | `224`       |
| `--mode`       | Which model to train: `cnn`, `vgg16`, or `both`  | `both`      |
| `--augment`    | Enable data augmentation (horizontal flip + rotation) | off    |
| `--lr`         | Learning rate for SGD optimizer                  | `0.005`     |
