# Planet Hunters · Exoplanet detection

**How can a model score 99.12% accuracy and miss every candidate?** In my Inspirit AI project, only five of 570 stellar light curves carried a positive label. The k-nearest neighbours (KNN) baseline classified every curve as negative. A convolutional neural network (CNN) flagged six curves, including four of the five positives.

![KNN detected zero of five positives. CNN detected four of five with two false alarms.](https://raw.githubusercontent.com/ryanch3nn/planet-hunters/d76dd04174e41e6b87b92397b7a205720867bfc7/detections.svg)

## Confusion matrices

Rows show the dataset labels. Columns show the predictions. The bottom row answers the question that motivated this comparison — how many labelled candidates did each model find?

![KNN counts by row are 565, 0 and 5, 0. CNN counts by row are 563, 2 and 1, 4.](https://raw.githubusercontent.com/ryanch3nn/planet-hunters/d76dd04174e41e6b87b92397b7a205720867bfc7/matrices.svg)

| Model | Accuracy | Recall | Precision | F1 |
| --- | ---: | ---: | ---: | ---: |
| KNN | 99.12% | 0% | Undefined | 0% |
| CNN | 99.47% | 80% | 66.67% | 72.73% |

KNN made no positive predictions, so its precision has a zero denominator. For the CNN, a reviewer would inspect six flagged light curves to recover four labelled positives. One candidate would still be missed. A flag calls for follow-up and does not confirm a planet.

**Limits of the comparison.** These counts come from the saved KNN and CNN notebook outputs. The CNN used the same 570 examples for validation during training, so these are exploratory results. With just five positives, a single detection changes recall by 20 percentage points.

## What happened during training?

The CNN trained for 20 epochs with a batch size of 64 on training data balanced using SMOTE. The lowest recorded validation loss was 0.0519 at epoch 4. Training loss continued to fall overall, while validation loss ended at 0.0595. That gap is a reason to test early stopping on a separate validation set.

![Log-scale loss plot. Training loss fell from 0.3936 to 0.0028. Validation loss fell from 0.0966 to 0.0595.](https://raw.githubusercontent.com/ryanch3nn/planet-hunters/d76dd04174e41e6b87b92397b7a205720867bfc7/loss.svg)

[figures.py](figures.py) redraws all three charts from the saved counts and epoch logs. The original course notebooks, weights and dataset are excluded. The figures use the notebook evaluation split, separate from the Streamlit demo that resampled test examples.

## Run the scoring tool

Use Python 3.10+ with the standard library.

```sh
python -m unittest -v
python evaluate.py example.csv
python figures.py
```

[example.csv](example.csv) contains **six synthetic rows** for testing the scorer. At 0.5, it gives two true positives, two true negatives, one false positive and one false negative. Precision and recall both equal 2/3. Running the example does not retrain the models.

## Design for an independent test

1. Split by star before preprocessing. Fit the scaler and apply SMOTE on training data only. Keep the original class distribution in validation and test data.
2. Choose the epoch and threshold on validation data. Freeze the model and evaluate both approaches on the same untouched test stars.
3. Export a CSV with columns `star_id,label,score`. Use one unique ID per star, binary labels (1 for a candidate, 0 otherwise) and scores from 0 to 1.
4. Run `python evaluate.py predictions.csv --threshold 0.5` with the chosen threshold. The scorer counts ties as positive. The original CNN notebook used a strict greater-than comparison.

For visual inspection, plot raw flux against observation time. The course pipeline also computes Fourier magnitudes, which belong on a frequency axis.
