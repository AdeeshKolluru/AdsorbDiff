

# AdsorbDiff: Posicionamiento de Adsorbatos mediante Difusión Condicional de Eliminación de Ruido [ICML 2024]

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/AdeeshKolluru/AdsorbDiff/blob/main/LICENSE)
[![ArXiv](http://img.shields.io/badge/cs.LG-arXiv%3A2305.01140-B31B1B.svg)](https://arxiv.org/abs/2405.03962)

Este es el repositorio oficial de código para el artículo [AdsorbDiff: Posicionamiento de Adsorbatos mediante Difusión Condicional de Eliminación de Ruido](https://arxiv.org/abs/2405.03962), aceptado en la *International Conference on Machine Learning, 2024*.

Si tienes alguna pregunta, inquietud o solicitud de funcionalidades, no dudes en enviarme un correo electrónico a [mi dirección](mailto:kolluru.adeesh@gmail.com).

<img width="800" alt="adsorbdiff_mainfig" src="https://github.com/AdeeshKolluru/AdsorbDiff/assets/43401571/dfb1d2f4-9e56-4333-ae95-a8062e24af7a">


## Instalación 

```
conda create -n adsorbdiff python=3.10
conda activate adsorbdiff
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.2.0+cu118.html

git clone https://github.com/AdeeshKolluru/AdsorbDiff.git
cd AdsorbDiff
pip install -r requirements.txt
pip install -e .

```

## Conjuntos de datos

### Creación de lmdbs para entrenar un modelo de difusión -
- Descarga las trayectorias ASE del conjunto de datos OC20-Dense [(enlace)](https://dl.fbaipublicfiles.com/opencatalystproject/data/adsorbml/oc20_dense_trajectories.tar.gz) así como los [mapeos](https://dl.fbaipublicfiles.com/opencatalystproject/data/adsorbml/oc20_dense_mappings.tar.gz).
- Descarga el subconjunto OC20-Dense de datos en formato lmdb con 244 combinaciones de superficie-adsorbato, utilizado para el Open Catalyst Challenge 2023 - [Enlace](https://dl.fbaipublicfiles.com/opencatalystproject/data/neurips_2023/oc20dense_is2re_train_v2.tar.gz)
- Encuentra los identificadores únicos (sids) iterando a través del lmdb anterior y guárdalos usando [este](https://github.com/AdeeshKolluru/AdsorbDiff/blob/main/scripts/create_unique_train_system_id.py) script.
- Luego, podemos crear los lmdbs de entrenamiento y validación de IDs usando [este](https://github.com/AdeeshKolluru/AdsorbDiff/blob/main/scripts/preprocess_train_lmdb_subsplits.py) script.
- Para generar lmdbs para el entrenamiento condicional, se puede utilizar [este](https://github.com/AdeeshKolluru/AdsorbDiff/blob/main/scripts/preprocess_train_all_lmdb.py) script.

O bien, puedes descargar directamente los lmdbs para el entrenamiento de difusión condicional [aquí](https://zenodo.org/records/11152248/files/train_conditional_lmdb.tar.gz).

### Creación de lmdbs para muestreo -

- Trayectorias ASE Val OOD - [descargar](https://dl.fbaipublicfiles.com/opencatalystproject/data/neurips_2023/oc20dense_is2re_val_ase.tar.gz).
- Para generar lmdbs val OOD a partir de trayectorias val OOD, se puede utilizar [este](https://github.com/AdeeshKolluru/AdsorbDiff/blob/main/scripts/preprocess_lmdb.py) script.
  
Subconjunto lmdb Val OOD - [descargar](https://zenodo.org/records/11152248/files/valood50_R1I0.1.tar.gz)

- Para generar lmdbs para las líneas base de AdsorbML, se puede utilizar [este](https://github.com/AdeeshKolluru/AdsorbDiff/blob/main/scripts/preprocess_val_relax_lmdb.py) script.

lmdb Val ID - [descargar](https://zenodo.org/records/11152248/files/adsorbdiff_valID_lmdb.tar.gz)

### Preentrenamiento en OC20 -
- lmdbs OC20 IS2RE - [descargar](https://dl.fbaipublicfiles.com/opencatalystproject/data/is2res_train_val_test_lmdbs.tar.gz).

## Puntos de control

### Difusión

PaiNN - [descargar](https://zenodo.org/records/11152248/files/PT_zeroshot_painn.pt) - _recomendado por tener una inferencia más rápida_

EquiformerV2 - [descargar](https://zenodo.org/records/11152248/files/PT_fewshot_eqv2_cond.pt)

### Optimización MLFF

Todos los puntos de control de OCP preentrenados se pueden descargar [aquí](https://github.com/FAIR-Chem/fairchem/blob/74624e690a62c525f40fbff83df6fd45a0d14ab8/src/fairchem/core/models/pretrained_models.yml) para la optimización MLFF.

## Entrenamiento, muestreo y relajación
El script bash para generar los comandos de entrenamiento, muestreo y relajación se encuentra en ```run.py```. Los distintos comandos en este archivo pueden utilizarse para diferentes casos.

## Citación
Por favor, considera citar nuestro artículo si te resulta útil. ¡Gracias!
```
@misc{kolluru2024adsorbdiff,
      title={AdsorbDiff: Adsorbate Placement via Conditional Denoising Diffusion}, 
      author={Adeesh Kolluru and John R Kitchin},
      year={2024},
      eprint={2405.03962},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```

## Agradecimientos
Esta base de código se construyó sobre los repositorios [ocp](https://github.com/Open-Catalyst-Project/ocp) y [Open-Catalyst-Dataset](https://github.com/Open-Catalyst-Project/Open-Catalyst-Dataset), así como adaptando código de [DiffDock](https://github.com/gcorso/DiffDock) y [AdsorbML](https://github.com/Open-Catalyst-Project/AdsorbML). ¡Por favor, cita estos trabajos también!
