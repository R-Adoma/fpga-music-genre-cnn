This folder intentionally includes only `genres.txt`.

The large derived arrays:

- `X_128.npy`
- `y_128.npy`

are not included in the publish bundle because they are large generated artifacts derived from GTZAN preprocessing.

To recreate them, first download and unzip GTZAN from Kaggle:

- https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification

Then arrange it under:

```text
gtzan/Data/genres_original/
```

Then run:

```bash
python pynq_cnn/01_preprocess.py
```
