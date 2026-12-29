# Robot fault data

Place the seven source CSV files in this directory before running the pipeline:

```text
normal.csv
fault1.csv
fault2.csv
fault3.csv
2021_59.csv
2021_60.csv
2021_61.csv
```

Each file must contain 12 numeric sensor columns. The CSV files are kept outside Git because they are raw datasets. The loader expects this directory at `./data` when commands are run from the repository root.
