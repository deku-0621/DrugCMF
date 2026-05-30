# datasets

The directory structure of each dataset is as follows:

```
{dataset}/
├── processed_full.csv      # Full dataset (all samples + IDs), used for generating .pt embeddings
├── random/
│   ├── processed_train.csv
│   ├── processed_val.csv
│   └── processed_test.csv
├── cold/                   # human only
│   ├── processed_train.csv
│   ├── processed_val.csv
│   └── processed_test.csv
└── cluster/                # bindingdb / biosnap only
    ├── processed_source_train.csv
    └── processed_target_test.csv
```

All CSVs have 6 columns:

| Column | Description |
|--------|-------------|
| SMILES | Compound SMILES string |
| Protein | Protein amino acid sequence |
| Y | Label (0/1) |
| Structure | SaProt-format protein structure sequence |
| SMILES_id | Unique numeric ID for the compound |
| Protein_id | Unique numeric ID for the protein |

- `processed_full.csv` — Full data, used by `get_embedding.py` to generate all `.pt` files
- `processed_*.csv` under each split — Sample subsets for train/validation/test, with `Protein_id` / `SMILES_id` consistent with `processed_full.csv`
