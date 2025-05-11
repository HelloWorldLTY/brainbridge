# This is the code repo for the paper: BrainBridge Characterizes Key Factors affecting Alzheimer's Disease and Associated Phenotypes

## Installation 🤔

Please refer our shared conda environment for installation. 

```
conda env create -f scbb.yml
```

Or you can refer [PaSCient](https://github.com/Genentech/pascient) to install it with pip.

## Training 📚

Atlas-level data are large... so we have provided two solutions for users with different RAM.

If your machine has RAM larger than 120 G, please consider using **train_npy.py** for faster training.

Otherwise, please consider using **train_memorymap.py** based on [memory map](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html) for lower memory cost.

## Inference 💭

Please refer our codes in **analyze** for evaluation and feature extraction.

## Datasets 🔢

To access the dataset, please follow our instructions in the manuscript:

All of the datasets used in this manuscript are publicly available. Accessing ROSMAP datasets requires an application. We summarize the dataset statistics and download information in Supplementary File 2. Supplementary File 2 can be found in our preprint released later.

## Acknowledgements 🙇

We thank developers of PaSCient and [SPOTLight](https://github.com/MarcElosua/SPOTlight) for their great contributions 😄.

## Citation

