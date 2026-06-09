DBHN-Net: Dual-Branch Hybrid Neural Network For Low-Complexity Monaural Speech Enhancement

Already accepted by IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI).

Paper link:https://ieeexplore.ieee.org/document/11538354

Included:

- `main_annsnn.py`
- `mase_solver_annsnn.py`
- `dataset/`
- `utils/`
- `nets/`
- `configs/train_configannsnn.toml`
- runtime output folders: `Logger/`, `Loss/`, `CheckpointPath/`, `BestModel/`, `Json/`
- placeholder data folders under `data/`


Here is an explanation of each file:

The files in the dataset folder are for data preprocessing.
The files in the nets folder contain the network model architectures, including various models with different parameters.
The files in the configs folder are configuration files, covering parameters such as data paths, model selection, training strategies, and STFT settings.
The files in the utils folder include various utility tools and loss functions.
The Json folder is used to save files generated during runtime.
Among them, enhancement_vb.py and enhancement_wsjdns.py are scripts for enhancing the test sets of different datasets, with the difference being the sampling rates of 48kHz and 16kHz respectively.


Before running:

1、Prepare the training set, validation set, and test set in .wav format, and put the relevant paths in the configs/train_configannsnn.toml file.
2、Set up all the environments listed in the requirements file.


```bash
python main_annsnn.py
```
