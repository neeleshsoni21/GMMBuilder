# GMMBuilder

GMMBuilder fits full-covariance Gaussian mixtures to cryo-EM and cryo-ET density maps. It writes IMP GMM text with component weights, centers and covariances, and can reconstruct density as an MRC map. A mask lets you allocate different numbers of components to two regions.

## Simulated Nup85 example

Create and activate the Conda environment.

```sh
conda create -n gmmbuilder --override-channels -c conda-forge \
  python=3.12 imp numpy scikit-learn matplotlib
conda activate gmmbuilder
```

From the project root, unpack the input, mask, and structure once.

```sh
unzip -nj examples/nup85/Nup85_Simulated_Map_10.mrc.zip \
  Nup85_Simulated_Map_10.mrc -d examples/nup85
unzip -nj examples/nup85/Nup85_loopRemoved_MaskMap_10.mrc.zip \
  Nup85_loopRemoved_MaskMap_10.mrc -d examples/nup85
unzip -nj examples/nup85/nup85_AF.pdb.zip nup85_AF.pdb -d examples/nup85
```

Run both fits from the project root.

```sh
python src/fit_gmm.py examples/nup85/Nup85_Simulated_Map_10.mrc \
  --components 25 --output output/nup85_unmasked.txt

python src/fit_gmm.py examples/nup85/Nup85_Simulated_Map_10.mrc \
  --mask examples/nup85/Nup85_loopRemoved_MaskMap_10.mrc \
  --components 18 --masked-components 7 --output output/nup85_masked.txt
```

Each command writes a text model and a reconstructed `.mrc` with the same base name. Supply a mask on the reference map's grid. The masked fit divides the voxels at the mask threshold and gives the two fitted mixtures equal total weight.

The example includes a ChimeraX script in `examples/nup85/` that loads the input, both reconstructions, and the Nup85 PDB. Its paths are relative to that example directory.

## Source files

- `src/fit_gmm.py` is the command-line entry point for both fits.
- `src/ETMap.py` reads the density and mask, fits the mixtures, and exports the GMM text and MRC reconstruction.
