# Fruit & Vegetable Classification with Neural Networks

Project for *Statistical Methods for Machine Learning* (MSc Data Science and Economics, University of Milan).

Train TensorFlow/Keras networks to classify the 10 most frequent fruit/vegetable **types** (apple, banana, plum, pepper, cherry, grape, tomato, potato, pear, peach) from 32x32 RGB images of the [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits) dataset (CC BY-SA 4.0). Architectures and training parameters are compared; test error is the multiclass **zero-one loss**.

## Structure
```
src/          data loading, models (MLP, VGG16-style, ResNet-34), training, tuning
notebooks/    Script_final.ipynb - experiments, runs end to end
reports/      Essay.pdf and figures/
requirements.txt
```

## Usage
```bash
pip install -r requirements.txt
kaggle datasets download -d moltean/fruits -p data   # needs a Kaggle API token (~/.kaggle/kaggle.json)
unzip data/fruits.zip -d data
jupyter notebook notebooks/Script_final.ipynb
```
The notebook also runs on Google Colab (badge inside). Decoded images are cached as `.npz` after the first run.

## Experiments
1. MLP baseline (SGD) -> Nesterov momentum + exponential LR decay -> dropout -> L1/L2.
2. Random search over depth, width, dropout, L1/L2 for SGD and Adamax (single hold-out validation set).
3. VGG16-style CNN (BatchNorm, compact head) and ResNet-34.

See [reports/Essay.pdf](reports/Essay.pdf) for results and discussion.

## License
MIT - see [LICENSE](LICENSE).
