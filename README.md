# Planet Hunters | Exoplanet candidate evaluation

I explored exoplanet classification with Inspirit AI. A nearest-neighbours baseline reported over 99% accuracy. With rare positive examples, I wanted to know how many candidates the classifier actually found. I explored CNN predictions and confusion matrices in a Streamlit notebook.

This repository adds an independent scoring tool for that question. The original class notebook, model weights and dataset are excluded. The example below uses **synthetic predictions**. No held-out model result is claimed.

## Try it locally

Python 3.10+ with the standard library is enough.

```sh
python -m unittest -v
python evaluate.py example.csv
```

The six example rows contain two true positives, one false negative, one false positive and two true negatives at a threshold of 0.5. Precision and recall are both 2/3.

## How to evaluate the real model

1. Keep the original test stars separate. Fit the scaler on training observations only. Apply SMOTE only to training samples. The class dashboard also resampled test examples, so its matrix cannot establish real-world precision.
2. Choose a threshold on a separate validation split. Freeze the scaler, model and threshold before scoring test data. Keep observations of the same star in one split.
3. Export one row per test star with a unique star_id, binary label (1 for a candidate, 0 otherwise) and score from 0 to 1. Convert the original 1/2 labels to 0/1 once.
4. Run `python evaluate.py predictions.csv --threshold 0.5` using the chosen threshold. Compare KNN and CNN on identical stars. Report counts alongside recall, precision and F1. For a small number of candidates, each miss can substantially change recall.

The tool checks rows and computes metrics. It cannot verify how predictions were generated. A positive classification is a candidate for follow-up, not confirmation of a planet.

## Plotting note

The course pipeline computes Fourier magnitudes before smoothing and scaling. Plot the original flux against observation time to inspect a transit. Plot Fourier features against frequency bins separately.
