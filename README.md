## 🔍 Analyze the Perplexity Evaluation Results

### ☝️ Easy Get Started

You should first get the `.csv` and `.parquet` files (you actually only need one data type) from the google drive [[Link]](https://drive.google.com/drive/folders/1M95WGPbNJ4BDLErd0hPESSLqrYz0nGam?usp=sharing) and store them inside the `data` folder. These will serve as the entries for the $X$ covariates.

For the response $y$, you can either use the existing `wikiqa.json` file, or you can use the `gsm8k.json` file for the `WikiQA` and `GSM8K` benchmarks, or you can choose your own benchmark -- as long as it follows the same format (the key in the `json` file should be some column name in the $X$ covariates).

### 📃 File Structure

Below we briefly describe the file structure of the project.

```{bash}
.
├── data/
│   ├── merged_results_avg_logprob.csv
│   └── wikiqa.json
├── algo.py # all the filtering/regression algorithms go here
├── demo.py # a demo of the full pipeline
├── loader.py # a helper function to load the data
```

To use a demo that performs penalized (Lasso) regression on the sample data $X$ and $y$, you can just take a look at the `demo.py` file.

```{bash}
python demo.py
```

You can also view some visualizations of the _correlation analysis_ inside the `output/` folder.