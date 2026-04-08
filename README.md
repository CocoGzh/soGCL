# soGCL

## Overview

Spatial transcriptomics (ST) enables gene expression mapping within tissue architecture, yet integrating data across 
disparate slices, organs, platforms, and species remains a formidable challenge. Here, we present soGCL, a spatial graph 
contrastive learning framework for robust and scalable ST integration. soGCL constructs localized neighbor graphs and 
learns a unified latent space via a parameter-shared graph attention encoder. To ensure high-fidelity integration, we 
incorporate gene expression and graph topology reconstruction as auxiliary constraints, while a memory-efficient graph 
sampling strategy empowers the analysis of large-scale datasets. Benchmarking across diverse scenarios—including 
biological replicates, cross-organ, cross-platform, 3D slice reconstruction, and interspecies embryonic 
comparisons—demonstrates that soGCL consistently outperforms existed methods in batch effects removal, alignment 
accuracy, and biological specificity preservation. Notably, embedding-based similarity analysis enables quantitative 
calibration of developmental chronologies in different species, and reveals non-linear, domain-specific aging dynamics 
in the kidney. Collectively, soGCL provides a unified, scalable solution for ST integration, facilitating systematic 
exploration of biological organization across spatial, temporal, and evolutionary dimensions.

![](./Figure_main.jpg)

## Doc

Tutorials can be seen in the tutorials_github folder.

## Prerequisites

### Data

The data can be download in [google driver](https://drive.google.com/drive/folders/1wQXD1ecYIZF9GaXY8oz3zYC4om_uGDtP?usp=drive_link)

The URL is: https://drive.google.com/drive/folders/1wQXD1ecYIZF9GaXY8oz3zYC4om_uGDtP?usp=drive_link

### Base environment

#### Declaration: All of our experiments were implemented in Windows 10 and python 3.11 environment. We also provide a linux ubuntu 22.04 installation pipeline, but the linux results are not exactly consistent with the Windows 10 results. One variation of result can be seen in Epigenomics mouse_brain_dataset_1 in tutorial1. This may be due to differences in numpy's underlying math libraries or compilers used across the two systems.

It is recommended to use a Python version  `3.11`.

* Set up conda environment for soGCL:
```
conda create -n soGCL python==3.11
```
* Activate soGCL environment:
```
conda activate soGCL
```
* Pytorch and DGL are 2 key libraries for soGCL. When configuring a server with various CUDA versions, conda offers more flexible environment management. On a personal computer, however, pip often provides a quicker installation. The official conda and pip command and other versions of pytorch and dgl can be found from
[torch](https://pytorch.org/) and [dgl](https://www.dgl.ai/pages/start.html). You need to choose the appropriate dependency pytorch and dgl for your own environment, and we recommend the 
  pytorch==2.1.2+cu118 and dgl==2.2.1+cu118. 
* For torch:
```
conda install pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=11.8 -c pytorch -c nvidia
```
* For dgl:
```
pip install  dgl -f https://data.dgl.ai/wheels/torch-2.1/cu118/repo.html
```
Additionally, we've noticed that the command 'pip install dgl' occasionally fails to install the CUDA-compatible version of DGL correctly. 
To address this, we have uploaded the dgl-2.2.1+cu118.whl file to 

https://drive.google.com/drive/folders/18tcl-PRdK9j-W59GUPdsKgy_04IJvz05

After downloading the file, 'cd' to the directory and pip install it. For example, 
```
For windows
pip install dgl-2.2.1+cu118-cp311-cp311-win_amd64.whl
For linux
pip install dgl-2.2.1+cu118-cp311-cp311-manylinux1_x86_64.whl
```
You can find the “dgl.whl” package suitable for your system in the URL：
https://data.dgl.ai/wheels/cu118/repo.html


* We also tried other version combinations of pytorch and DGL, and all of them produced similar results including.
* pytorch==2.2.0+cu118 and dgl==2.4.0+cu118
```
conda install pytorch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install  dgl -f https://data.dgl.ai/wheels/torch-2.2/cu118/repo.html
```
* pytorch==2.3.0+cu121 and dgl==2.4.0+cu121
```
conda install pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install  dgl -f https://data.dgl.ai/wheels/torch-2.3/cu121/repo.html
```
* pytorch==2.4.0+cu124 and dgl==2.4.0+cu124
```
conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.4 -c pytorch -c nvidia
pip install  dgl -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
```


#### If you want to use the R clustering algorithm mclust in python.
* Install R first. 
```
conda install -c conda-forge r-base==4.2.0
```
* Then, install r-mclust
```
conda install -c conda-forge r-mclust
```
* Finally, install rpy2
```
conda install rpy2 
```
or
```
pip install rpy2 
```
Note, if an R environment already exists, you can simply point to and use it in jupyter.
```
import os
os.environ['R_HOME']='/user/anaconda3/envs/soGCL/1ib/R'
```

* Additionally, you need to install the following packages:
```
pip install scanpy==1.9.3
pip install anndata==0.9.2
pip install numpy==1.26.4
pip install POT
pip install louvain
pip install leidenalg
pip install harmonypy
```

* Use R in python
```
conda install -c conda-forge r-base==4.2.0
conda install -c conda-forge r-mclust
pip install rpy2==3.5.1
```
* Install jupyter
```
pip install ipykernel
python -m ipykernel install --user --name=stagg --display-name stagg
```

## Installation
For a more detailed description of the experimental environment, please refer to the following:
```
The "requirements.txt"
```