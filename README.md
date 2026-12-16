# Pokémon Niche Autoencoder

## Overview

This project applies an autoencoder to Pokémon base statistics and categorical features, then explores the learned latent representation using PCA and k-means clustering. A simple rule-based classifier assigns descriptive battle-role labels to the resulting clusters.

## Methods

1. Selects base stats, generation, legendary status, and Pokémon types.
2. One-hot encodes categorical variables and scales the resulting feature matrix.
3. Trains a dense autoencoder with an eight-unit latent layer.
4. Uses a held-out validation sample and early stopping to monitor reconstruction loss.
5. Applies PCA to visualize the latent representation.
6. Evaluates candidate k-means cluster counts from 2 through 12 using average silhouette width.
7. Summarizes cluster characteristics and applies transparent, rule-based niche labels.

The niche names are heuristic descriptions based on thresholds in the code; they are not externally validated competitive classifications.

## Data

- `Pokemon Categories Autoencoder/pokemon.csv` — Pokémon information used by the analysis.
- `Pokemon Categories Autoencoder/pokemon_clusters.html` — an exported interactive visualization, if present in the repository.

Retain the original dataset attribution and license when redistributing the data.

## Requirements

This project uses R packages `keras3`, `tidyverse`, `caret`, `plotly`, `cluster`, and `htmlwidgets`, plus TensorFlow through the Python environment configured by `py_require()` (Python 3.9–3.10).

Install the R packages:

```r
install.packages(c("keras3", "tidyverse", "caret", "plotly", "cluster", "htmlwidgets"))
```

Then open `Pokemon Categories Autoencoder/Pokemon Categories Autoencoder.Rproj` in RStudio and run `PokemonAutoencoder.R`. The first run may need to provision the Python/TensorFlow environment and can take several minutes.

## Reproducibility

The training/validation split and k-means initialization are seeded. Deep-learning results can still vary across software versions and hardware backends, so record your R, Python, TensorFlow, and Keras versions when reproducing results.

## Limitations and next steps

- Compare the autoencoder representation with PCA on the original scaled features.
- Report reconstruction error and silhouette scores, not only the selected cluster count.
- Inspect cluster stability across multiple seeds.
- Treat the rule-based niche classifier as an interpretation aid, not a predictive model.
