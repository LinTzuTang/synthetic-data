# Synthetic Data Module

Synthetic Data Module for Tabular Data (csv format)

**Features**
- Generate Synthetic Data
- Generate Statistic Quality Report
- Generate ML Efficacy Report 

**Environments setup**
```
pip install -r requirements.txt
```

## Generate Synthetic Data

Get synthetic data (.csv) and synthetic data genarator model file (.pkl) in output directory
 
Usage: [cmd_example.sh](cmd_example.sh)
```bash
python synth_data.py --synth_model {合成資料模型} \
                    --input_path {真實訓練資料csv檔案路徑} \
                    --output_dir {輸出存放的目錄} \
                    --primary_key {資料表單中的key欄位名稱}  \
                    --num_rows {輸出合成資料表裡的row數量，預設為200} \
                    --save_output \
                    --save_model
```
說明
- 合成資料模型 (--synth_model)，目前支援四種: 
    -  CTGAN, CopulaGAN, GaussianCopula, TVAE
- 輸出的合成資料檔名為: {input csv檔名}_{合成資料模型}_output.csv
- 輸出的合成資料模型檔名為: syn_model_{合成資料模型}.pkl

## Generate Statistic Quality Report
Evaluation Statistical Benchmarks Between Real and Synthetic Data

Get stat. quality reports (.csv) and stat. images in output directory

Usage: [cmd_report_example.sh](cmd_report_example.sh)
```bash
python report.py --root_dir {根目錄} \
                --output_dir {輸出存放的目錄} \
                --task_type {任務目的(分類or回歸)} \
                --exp_id {實驗的ID} \
                --syn_model {合成資料模型} \
                --real_train {真實訓練資料的csv檔案路徑} \
                --real_test {真實測試資料的csv檔案路徑} \
                --syn_train {合成訓練資料的csv檔案路徑} \
                --primary_key {資料表單中的key欄位名稱} \
                --target {資料表單要預測的target欄位名稱} \
                --save_fig 
```
說明
- 合成資料模型 (--synth_model)，目前支援四種: 
    -  CTGAN, CopulaGAN, GaussianCopula, TVAE
- 輸出的圖片存放在: 輸出存放的目錄 (--output_dir) /images
- 輸出的報告檔名為: report_stat_{實驗的ID}.csv


### Statistic Images Output for House Price Dataset

Real Data "y" Distribution: [Real_data_yDist.jpg](data_example/outputs_reg/images/Real_data_yDist.jpg) 
<!-- ![data_example/outputs_reg/images/Real_data_yDist.jpg](data_example/outputs_reg/images/Real_data_yDist.jpg) -->
<img src="./data_example/outputs_reg/images/Real_data_yDist.jpg"  width="300">

<br/>

Real Data Correlation Heatmap: [Real_data_corr.jpg](data_example/outputs_reg/images/Real_data_corr.jpg) 
<!-- ![Real_data_corr.jpg](data_example/outputs_reg/images/Real_data_corr.jpg)  -->
<img src="./data_example/outputs_reg/images/Real_data_corr.jpg"  width="500" height="250">

<br/>

CTGAN Synthetic Data "y" Distribution: [SDMetrics_CTGAN_yDist.jpg](data_example/outputs_reg/images/SDMetrics_CTGAN_yDist.jpg) 
<!-- ![SDMetrics_GaussianCopula_yDist.jpg](data_example/outputs/images/SDMetrics_CTGAN_yDist.jpg)  -->
<img src="./data_example/outputs_reg/images/SDMetrics_CTGAN_yDist.jpg"  width="500" height="220">

<br/>

CTGAN Synthetic Data Correlation Heatmap:  [SDMetrics_CTGAN_corr.jpg](data_example/outputs_reg/images/SDMetrics_CTGAN_corr.jpg) 
<!-- ![SDMetrics_CTGAN_corr.jpg](data_example/outputs/images/SDMetrics_CTGAN_corr.jpg)  -->
<img src="./data_example/outputs_reg/images/SDMetrics_CTGAN_corr.jpg"  width="500" height="220">

### Synthetic Data Quality Report

CTGAN Synthetic Data Quality Report - Column Shape: 
[SDMetrics_CTGAN_ColShape.jpg](data_example/outputs_reg/images/SDMetrics_CTGAN_ColShape.jpg) 
<!-- ![SDMetrics_CTGAN_ColShape.jpg](data_example/outputs/images/SDMetrics_CTGAN_ColShape.jpg)  -->
<img src="./data_example/outputs_reg/images/SDMetrics_CTGAN_ColShape.jpg"  width="500">

<br/>

CTGAN Synthetic Data Quality Report - Column Pair Trends: 
[SDMetrics_CTGAN_ColPair.jpg](data_example/outputs_reg/images/SDMetrics_CTGAN_ColPair.jpg) 
<!-- ![SDMetrics_CTGAN_ColPair.jpg](data_example/outputs/images/SDMetrics_CTGAN_ColPair.jpg)  -->
<img src="./data_example/outputs_reg/images/SDMetrics_CTGAN_ColPair.jpg"  width="500">

<br/>

## Generate ML Efficacy Report 
Machine Learning Efficacy Benchmark using Models from Real and Synthetic Training Data


### Step 1: edit the data_config.json

for example: [data_config_reg.json](data_example/data_config_reg.json) :
"drop_cols" set column names to be dropped in machine learning model training stage. 
```json
{
	"primary_key":"Id",
	"target": "SalePrice",
	"drop_cols": ["MasVnrType", "Foundation", "ExterCond", "BsmtFinSF2", "Condition1", 
		"Exterior1st", "MiscVal", "ExterQual", "HeatingQC", "Alley", "MasVnrArea", 
		"PavedDrive", "TotalBsmtSF", "OpenPorchSF", "EnclosedPorch", "BsmtQual", 
		"Id", "BsmtFinType1", "BsmtFinSF1", "Heating", "TotRmsAbvGrd", "RoofMatl", 
		"Exterior2nd", "BsmtFinType2", "SalePrice", "ScreenPorch", 
		"WoodDeckSF", "Condition2", "3SsnPorch", "BsmtExposure", "BsmtUnfSF", "BsmtCond"]
}
```

### Step 2 run the following command
Usage: [cmd_report_example.sh](cmd_report_example.sh)

```bash
python ml_efficacy.py --root_dir "data_example/" \
            --output_dir "data_example/outputs_reg/" \
            --task_type "regression" \
            --exp_id "sample_exp_reg" \
            --syn_model "GaussianCopula" \
            --real_train "train_reg.csv" \
            --real_test "test_reg.csv" \
            --syn_train "train_reg_GaussianCopula_output.csv" \
            --train_dset "Train_reg" \
            --test_dset "Test_reg" \
            --syn_dset "Syn" \
            --data_config "data_example/data_config_reg.json" \
            --save_report 
```

The file structure looks like:
```bash
data_example/
    |- train_reg.csv   # "real" train data csv
    |- test_reg.csv    # "real" test data csv
    |- data_config.json # dataset config 
    |- outputs_reg/
        |- train_reg_GaussianCopula_output.csv # "synthetic" data output by syn. model GaussianCopula
        |- images/     # will output statistical images here
        |- reports/    # will output report raw data (csv) here

```
After execution above scripts:
You can get 
1. Synthetic data generator models (.pkl) in your "output_reg/" directory
2. Machine Learning Efficacy Report Summary: report_ml_{exp_id}.csv in "outputs_reg/"
    - sample ml report in regression task: [report_ml_sample_exp_reg.csv](data_example/outputs_reg/report_ml_sample_exp_reg.csv) 
    - sample ml report in classification task: [report_ml_sample_exp_cls.csv](data_example/outputs_cls/report_ml_sample_exp_cls.csv) 
3. Statistical Similarity Report Summary: report_ml_{exp_id}.csv in "outputs_reg/"
    - sample stat report in regression task: [report_stat_sample_exp_reg.csv](data_example/outputs_reg/report_stat_sample_exp_reg.csv) 
    - sample stat report in classification task: [report_stat_sample_exp_cls.csv](data_example/outputs_cls/report_stat_sample_exp_cls.csv) 


You can reference the [cmd_all-in-one.sh](exp_cmds/cmd_all-in-one.sh) and modify it for your experiment setting
