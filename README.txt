Repository note: The outputs/ checkpoints are not included in the repository file tree.
Download Supplementary_Code.zip from https://github.com/HYEONBINKIM-BBN/HBCNN/releases/tag/v1.0 for the complete package. Extract it and keep outputs/ alongside the notebooks and Python modules.

Supplementary_Code README
=========================

Package contents
----------------
- 01_Training.ipynb: trains FDCNN, HBCNN, and FBCNN models.
- 02_Ex_situ_transfer.ipynb: maps trained software weights to hardware-calibrated deterministic and Bayesian weight states.
- 03_Inference.ipynb: performs ID/OOD inference and reports accuracy, NLL, ECE, Brier score, and AUROC.
- 04_Additional_evaluation.ipynb: runs noise sweeps, reliability and uncertainty analyses, empirical sampling, and the accuracy-sigma trade-off.
- 05_2nd_Additional_evaluation.ipynb: runs mapping ablation, independent effective-weight variation, retention, full hardware-path raw-trace inference, matched BG/TG library evaluation, and variation stress tests.
- common.py, models.py, mapping.py, utils.py, plotting.py: source-code modules used by the notebooks.
- Weight_mapping.csv: hardware-calibrated weight table for ex-situ transfer.
- Weight_mapping_BG_19_95.csv and Weight_mapping_TG_19_95.csv: matched-size bottom-gate and top-gate libraries, each containing 19 deterministic and 95 Bayesian states.
- Retention_weight_mapping.csv: retention-specific conductance states measured at days 0, 7, 14, 21, and 28.
- WB_raw_data.csv: raw Bayesian-weight sample data used for empirical sampling analysis.
- WD_raw_data.csv: raw deterministic-weight traces used for HBCNN raw-trace inference.

The submission archive includes the source files, device CSV inputs, and checkpoints listed below. Image datasets, caches, historical evaluation outputs, and saved notebook execution outputs are excluded. Notebook source cells are retained without changes.

Included checkpoints
--------------------
Keep the bundled files in outputs/:

    fdcnn_software.pth, hbcnn_software.pth, fbcnn_software.pth
        Trained software models used for inference and as inputs to mapping.
    fdcnn_mapped.pth, hbcnn_mapped.pth, fbcnn_mapped.pth
        Hardware-calibrated models, including the saved FBCNN BatchNorm state.
    fdcnn_best_first50_for_hbcnn_dcl.pth
        FDCNN checkpoint selected within epochs 1-50 to initialize the HBCNN backbone.
    config.json
        Evaluation settings, including the seed, MC sample count, and ECE bins.
    fdcnn_mapping_summary.csv, hbcnn_mapping_summary.csv, fbcnn_mapping_summary.csv
        Mapping settings and scales. The empirical raw-trace evaluations read these scales.

Software requirements
---------------------
The code requires Python and PyTorch. The main required packages are:

    python >= 3.9
    numpy
    pandas
    torch
    torchvision
    matplotlib
    scipy
    jupyter or notebook

A CUDA-enabled GPU is recommended for training and Monte Carlo inference, but the code can also run on CPU.

Example setup
-------------
Create and activate a Python environment, then install PyTorch/torchvision according to the official PyTorch instructions for the available CUDA or CPU environment. Install the remaining packages as follows:

    pip install numpy pandas matplotlib scipy jupyter

Data
----
CIFAR-10, SVHN, and CIFAR-100 are automatically downloaded by torchvision to the directory specified by Config.data_dir in common.py. The default path is:

    ./data

TinyImageNet is downloaded automatically when the corresponding OOD evaluation is requested. If internet access is unavailable, manually place the TinyImageNet validation split under:

    ./data/tiny-imagenet-200/

The device-calibrated mapping data required for the manuscript analyses are included in this package.

How to run
----------
Extract the archive and launch Jupyter from the package root. To evaluate the bundled checkpoints, start with 03_Inference.ipynb, then run the desired sections of 04 or 05. Notebooks 01 and 02 are optional for this workflow. Run them in a separate extracted copy to retrain or remap without overwriting the supplied checkpoints.

1. Training

    01_Training.ipynb

This generates software model checkpoints and training metrics under ./outputs/.

2. Ex-situ hardware-calibrated transfer

    02_Ex_situ_transfer.ipynb

This generates mapped model checkpoints and mapping-summary files under ./outputs/.

3. Inference and ID/OOD evaluation

    03_Inference.ipynb

This evaluates the software and mapped FDCNN/HBCNN/FBCNN models and exports the main performance metrics, reliability-curve data, OOD ROC data, and prediction-level results.

4. Additional revision analyses

    04_Additional_evaluation.ipynb

This generates the original revision analyses listed above.

5. Second-revision analyses

    05_2nd_Additional_evaluation.ipynb

Run the setup and helper cells before selecting an experiment. The retention section is independent of those cells and directly calls run_retention_analysis() in utils.py. It requires outputs/hbcnn_software.pth, Retention_weight_mapping.csv, and the local CIFAR-10, SVHN, CIFAR-100, and TinyImageNet datasets. It does not download data or require a mapped checkpoint.

The three conditions use a common Day 0 mapping to the retention-specific library (9 deterministic and 45 Bayesian states): fixed assignments and scales, fixed assignments with scale recalibration, and per-time recalibration and remapping. All use 30 Monte Carlo samples, with no training or BatchNorm recalibration. To validate the mapping and Day 0 consistency without evaluating the datasets:

    from utils import run_retention_analysis
    run_retention_analysis(validate_only=True)

Benchmark image datasets are not included. Run 03_Inference.ipynb to prepare the datasets, or place existing copies under ./data/ before running retention. The supplied checkpoints are inputs; the notebooks generate evaluation results locally.

Notebook Section 5 compares FDCNN, HBCNN, and FBCNN using Weight_mapping_BG_19_95.csv and Weight_mapping_TG_19_95.csv. Run the setup and helper cells first; the other experiments do not need to run. Each library is mapped from the same software checkpoints using the original scaling and distance rules, with FBCNN BatchNorm recalibration. FDCNN is evaluated once (seed 42); HBCNN and FBCNN use seeds 42, 43, and 44, with 30 Monte Carlo samples and 15 ECE bins. Only means are displayed in the two result tables. Mapping diagnostics are temporary, and existing checkpoints and earlier experiment outputs are not overwritten.

Notebook Section 6 compares three fixed-assignment variation conditions for HBCNN and FBCNN, starting from the bundled mapped checkpoints. The relative-factor standard deviations (mu_D, mu_B, sigma_B) are (3.22%, 3.97%, 21.93%) for original_variation, (12.75%, 103.77%, 133.32%) for run_a, and (103.77%, 103.77%, 133.32%) for run_b. Independent Gaussian factors have mean 1 and these pre-clipping standard deviations; the values are not hard bounds on perturbation. Mean-component factors are clipped at zero, sigma factors at 1e-6, and resulting sigma values at 1e-12. Effective weight signs are preserved. State assignments, scales, and BatchNorm remain fixed, with no remapping, recalibration, or training. Variation seeds are 1001-1005, with 30 Monte Carlo samples, 15 ECE bins, and SVHN OOD evaluation. FBCNN has no deterministic-weight component, so its run_a and run_b results are shared. The comparison excludes the unperturbed baseline and reports means and sample standard deviations across the five seeds.

Main outputs
------------
The main output directory is:

    ./outputs/

The most compact summary file for the main model comparison is:

    outputs/all_model_eval_summary.csv

Additional revision-analysis results are saved mainly under:

    outputs/revision/metrics/
    outputs/revision/figures/
    outputs/revision/tables/

Second-revision metrics and figures are saved in the corresponding second_additional/ subdirectories. Retention saves full-precision metrics, a formatted response table, state assignments, scales, and validation metadata under outputs/revision/metrics/second_additional/retention/. Retention figures are under outputs/revision/figures/second_additional/retention/. The three OOD datasets are reported separately.

Matched BG/TG results are saved under outputs/revision/metrics/second_additional/bg_tg_19_95/ as bg_19_95_table.csv and tg_19_95_table.csv. These contain mean accuracy (%), NLL, ECE, Brier score, and separate AUROCs for SVHN, CIFAR-100, and TinyImageNet. The full-precision per-seed metrics and input-library hashes are retained in bg_tg_19_95_metrics.csv. Files are updated after each completed seed.

Variation-stress results are saved under outputs/revision/metrics/second_additional/worst_case_dtd/. The compact comparison is table_s19_extended_summary.csv; per-seed results are in table_s19_extended_metrics.csv, and the three input conditions are in variation_parameters_percent.csv. Accuracy is a fraction in the per-seed file and a percentage in the summary. Standard deviations use the sample estimator (ddof=1).

Important settings
------------------
Default settings are defined in the Config dataclass in common.py. Key settings include:

    seed = 42
    batch_size = 64
    fdcnn_epochs = 100
    hbcnn_dcl_snapshot_epoch = 50
    hbcnn_bfcl_epochs = 50
    fbcnn_epochs = 100
    fdcnn_lr = 1e-3
    hbcnn_bfcl_lr = 1e-3
    fbcnn_lr = 1e-3
    bayesian_weight_decay = 0.0
    beta_type = 1e-4
    prior_sigma = 0.006
    posterior_init_sigma = 0.006
    hbcnn_prior_sigma = 0.006
    hbcnn_posterior_init_sigma = 0.006
    fbcnn_prior_sigma = 0.012
    fbcnn_posterior_init_sigma = 0.012
    mc_val_samples = 10
    mc_test_samples = 30
    ece_bins = 15
    ood_datasets = SVHN, CIFAR100, TinyImageNet
    data_dir = ./data
    out_dir = ./outputs
    weight_mapping_csv = Weight_mapping.csv

The Bayesian training notebooks override the generic defaults:

    HBCNN: beta_type = 1e-2, prior_sigma = 0.004, posterior_init_sigma = 0.0005
    FBCNN: beta_type = 1e-4, prior_sigma = 0.025, posterior_init_sigma = 0.025

Saved Bayesian checkpoints record their model-specific settings. Monte Carlo inference uses 30 samples by default. Minor numerical differences may occur depending on hardware, CUDA, PyTorch, and torchvision versions.
