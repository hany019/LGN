# LGN: protein-ligand binding affinity prediction with graph neural networks

Master's thesis, MSc in Artificial Intelligence, Universitat Rovira i Virgili.

This repository holds the code for my thesis on predicting protein-ligand binding affinity with graph neural networks (PyTorch, DGL, trained on GPU when available). A protein-ligand complex is turned into graphs, and the model predicts one binding affinity value per complex.

## Method

The `LGN` model (`utils/model.py`) joins three parts and feeds them to a final linear prediction layer:

- a graph network on the ligand molecule (`utils/model_ligand.py`)
- a graph network on the protein-ligand complex (`utils/model_complex.py`)
- a fingerprint vector of 1914 values, passed through a linear layer (`utils/preprocess_fpe.py`)

Training (`main.py`) uses Adam with MSE loss. Seeds are fixed for repeatable runs. The script prints Pearson correlation (Rp), RMSE and MAE for the training and test sets each epoch.

## Data

- Training set: PDBbind v2016 refined set (`PDBBind_v2016_refined_set`)
- Evaluation set: PDBbind v2016 core set (`PDBBind_v2016_core_set`)
- `database/` contains `CoreSet.dat`, `INDEX_refined_data.2016`, and a zipped preprocessed dataset.

The PDBbind structure folders are expected in a `dataset/` folder. Note that the paths in `utils/data_loader.py` are written Windows-style (`dataset\coreset`).

## How to run

Main libraries used in the code: PyTorch, DGL, DGL-LifeSci, RDKit, ODDT, DeepChem, BioPandas, scikit-learn, SciPy, NumPy, pandas, tqdm, prefetch_generator.

1. Preprocess the data and save the graphs: `python preprocess.py`
2. Train and evaluate: `python main.py`

Options for `main.py` include `-data`, `-data_val`, `-num_epochs` (default 20), `-batch_size` (default 128), `-lr` (default 0.0001), `-l_num`, `-h_dim`, `-seed` and `-device`. Run `python main.py -h` for the full list.

## Credits

Parts of this code come from other people's work, as shown in the file headers:

- `utils/preprocess_complex.py` and `utils/preprocess_graph_constructor.py` start with the header "File Name: graph_constructor.py" and the contact jiang_dj@zju.edu.cn. This graph-construction code is not my own.
- `utils/preprocess_ligand.py` is marked "Author: Marc Moesser" and says it adapts functions from the ECIF script: https://github.com/DIFACQUIM/ECIF
- `utils/preprocess_fpe.py` also uses ECIF-style atom-pair features.

Thanks to the authors of these sources. Please check the original projects for their licenses and papers.
