"""
Synthetic Data Report Module for Real data and Synthetic Data Statistical Similarity Anaysis
"""
import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import norm
from sdmetrics.reports.single_table import QualityReport

logging.basicConfig(level=logging.INFO, format="%(asctime)s-%(levelname)s: %(message)s")


def get_metadata_dict(data_df=pd.DataFrame(), primary_key=""):
    """get metadata dictionary for given tabular dataframe
    the metadata dictionary is prepared for QualityReport

    Args:
        data_df (DataFrame): input dataFrame. Defaults to pd.DataFrame().
        primary_key (str): primary key for your tabular data. Defaults to "".

    Returns:
        python dict: metatdata for sdmetrics
    """

    dtype = data_df[primary_key].dtypes
    subtype = "integer" if dtype == np.int64 else "string"

    metadata_dict = {
        "primary_key": primary_key,
        "fields": {
            primary_key: {"subtype": subtype, "type": "id"},
        },
    }
    rest_col_list = data_df.columns.drop([primary_key])

    for col in rest_col_list:
        dtype = data_df[col].dtypes
        if dtype == np.int64:
            metadata_dict["fields"][col] = {"subtype": "integer", "type": "numerical"}
        if dtype == np.float64:
            metadata_dict["fields"][col] = {"subtype": "float", "type": "numerical"}
        if dtype == np.object:
            metadata_dict["fields"][col] = {"type": "categorical"}

    return metadata_dict


def get_stat_metrics(real_train_df, syn_train_df, primary_key):
    """get statistic metrics for given real data and synthetic data tabulars

    Args:
        real_train_df (DataFrame): real data tabular
        syn_train_df (DataFrame): synthetic data tabular
        primary_key (string): primary key for your tabular data

    Returns:
        stat_metrics (List[floats]): list of floats store statistical similarity metrics
        report (QualityReport): QualityReport object from sdmetrics
    """
    report = QualityReport()
    metadata_dict = get_metadata_dict(real_train_df, primary_key=primary_key)
    report.generate(real_train_df, syn_train_df, metadata_dict)

    Overall_score = report.get_score()

    report_colshape = report.get_details(property_name="Column Shapes").values

    TVCom_li = report_colshape[report_colshape[:, 1] == "TVComplement"][:, 2]
    KSCom_li = report_colshape[report_colshape[:, 1] == "KSComplement"][:, 2]
    TV_min, TV_max, TV_avg = TVCom_li.min(), TVCom_li.max(), TVCom_li.mean()
    KS_min, KS_max, KS_avg = KSCom_li.min(), KSCom_li.max(), KSCom_li.mean()

    report_colpair = report.get_details(property_name="Column Pair Trends").values
    CorrSim_li = report_colpair[report_colpair[:, 2] == "CorrelationSimilarity"][:, 3]
    CtinSim_li = report_colpair[report_colpair[:, 2] == "ContingencySimilarity"][:, 3]
    CorrSim_min, CorrSim_max, CorrSim_avg = (
        CorrSim_li.min(),
        CorrSim_li.max(),
        CorrSim_li.mean(),
    )
    CtinSim_min, CtinSim_max, CtinSim_avg = (
        CtinSim_li.min(),
        CtinSim_li.max(),
        CtinSim_li.mean(),
    )

    df_properties = report.get_properties()
    ColShape = df_properties[df_properties["Property"] == "Column Shapes"].values[0][1]
    ColPair = df_properties[df_properties["Property"] == "Column Pair Trends"].values[
        0
    ][1]

    stat_metrics = [
        TV_min,
        TV_max,
        TV_avg,
        KS_min,
        KS_max,
        KS_avg,
        ColShape,
        CorrSim_min,
        CorrSim_max,
        CorrSim_avg,
        CtinSim_min,
        CtinSim_max,
        CtinSim_avg,
        ColPair,
        Overall_score,
    ]

    return stat_metrics, report


def get_report_figs(report: QualityReport, save=False, savepath="", syn_model=""):
    """get statistic figures from the synthetic exp. report Object then save them to savepath

    Args:
        report (QualityReport): QualityReport from sdmetrics module
        save (bool): set True to save report image files. Defaults to False.
        savepath (str): image output directory. Defaults to "".
        syn_model (str): Synthetic Model name (CTGAN, GaussianCopula, CopulaGAN, TVAE). Defaults to "".

    Returns:
        fig_colshape: tabular column shapes similarity figure
        fig_colpair: tabular column pairs similarity figure
    """
    fig_colshape = report.get_visualization(property_name="Column Shapes")
    fig_colpair = report.get_visualization(property_name="Column Pair Trends")

    if save:
        fig_colshape.write_image(f"{savepath}/SDMetrics_{syn_model}_ColShape.jpg")
        fig_colpair.write_image(f"{savepath}/SDMetrics_{syn_model}_ColPair.jpg")

    return fig_colshape, fig_colpair


def update_exp_report(
    input_dir="", experiment_id="reg_01", output_dir="", report_type="stat"
):
    """update and save experiement report csv from input_dir to your output dir

    Args:
        input_dir (str): your input directory (contains csv files). Defaults to "".
        experiment_id (str): experiment ID. Defaults to "reg_01".
        output_dir (str): output directory to save report. Defaults to "".
        report_type (str): synthetic data exp. report type "stat" or "ml". Defaults to "stat".

    Returns:
        output_df (DataFrame): output report Dataframe
    """
    output_df_list = []
    csv_files = sorted(os.listdir(input_dir))
    for f in csv_files:
        if f.split("_")[1] == report_type and f[-4:] == ".csv":
            df = pd.read_csv(os.path.join(input_dir, f))
            output_df_list.append(df)

    if report_type == "ml":
        tmp_li = []
        for i, tmp_df in enumerate(output_df_list):
            if i == 0:
                tmp_li.append(tmp_df)
            else:
                tmp_li.append(tmp_df.loc[tmp_df["Synthetic Model"] != "-"])  #  "-" standed for RealData

        output_df = pd.concat(tmp_li)
        output_df.to_csv(
            os.path.join(output_dir, f"report_ml_{experiment_id}.csv"), index=False
        )
    else:
        output_df = pd.concat(output_df_list)
        output_df.to_csv(
            os.path.join(output_dir, f"report_stat_{experiment_id}.csv"), index=False
        )

    return output_df


def get_stat_images(data_df, target_col, data_name="Real_data", output_dir="output/"):
    """get statistical attributes for given DataFrame then save images and output to your output_dir

    Args:
        data_df (DataFrame): input dataframe
        target_col (string): target label column name
        data_name (str): title of image. Defaults to "Real_data".
        output_dir (str): output dir
    Returns:
        None
    Output:
        save real data the label y distribution
        1. Real_data_y_Dist.png
        2. Real_data_Corr.png
    """
    if data_df[target_col].dtype == object and isinstance(data_df.iloc[0][target_col], str):
        sns.histplot(data=data_df, x=target_col)
        plt.ylabel("Frequency")
        plt.title(f"{target_col} distribution")
        save_path = os.path.join(output_dir, data_name + "_yDist.jpg")
        plt.savefig(save_path)
        # plt.show()
        plt.clf()
    else:
        sns.distplot(data_df[target_col], fit=norm)
        (mu, sigma) = norm.fit(data_df[target_col])
        logging.info("\n mu = {:.2f} and sigma = {:.2f}\n".format(mu, sigma))
        plt.legend(
            ["Normal dist. ($\mu=$ {:.2f} and $\sigma=$ {:.2f} )".format(mu, sigma)],
            loc="best",
        )
        plt.ylabel("Frequency")
        plt.title(f"{target_col} distribution")

        save_path = os.path.join(output_dir, data_name + "_yDist.jpg")
        plt.savefig(save_path)
        # plt.show()
        plt.clf()

    plt.figure(figsize=(30, 8))

    fig = sns.heatmap(data_df.corr(), cmap="coolwarm", annot=True).get_figure()
    save_path = os.path.join(output_dir, data_name + "_corr.jpg")
    fig.savefig(save_path)

    fig.clf()

    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="data/")
    parser.add_argument("--output_dir", type=str, default="data/syn_data_output_v1/")
    parser.add_argument("--task_type", type=str, default="regression")
    parser.add_argument("--exp_id", type=str, default="reg_01")

    parser.add_argument("--syn_model", type=str, default="GaussianCopula", help="sythetic model type")
    parser.add_argument("--custom_setting",action="store_true",help="set for cunstom setting in Synthetic Model")

    parser.add_argument("--real_train", type=str,default="train.csv", help="real training data csv file path")
    parser.add_argument("--real_test", type=str,default="test.csv", help="real testing data csv file path")
    parser.add_argument("--syn_train", type=str,default="syn_train.csv", help="synthetic data csv file path")
    parser.add_argument("--primary_key", type=str, default="ID", help="primary key in your tabular data")
    parser.add_argument("--target",type=str, default="Target", help="target column name in your tabular data")
    parser.add_argument("--data_config", type=str, default=None, help="path to the data config json file")

    # parser.add_argument("--save_report", action='store_true', help="set for save report csv in reports dir.")
    parser.add_argument("--save_ml_model", action="store_true", help="set for save ml models to output_path")
    parser.add_argument("--save_fig", action="store_true", help="set for save figures in images dir.")

    args = parser.parse_args()
    ## data path and experiment config
    root_dir = args.root_dir  # "data/house_price/"
    dataset_name = os.path.basename(os.path.normpath(root_dir))
    syn_root_dir = args.output_dir
    output_dirname = os.path.basename(os.path.normpath(syn_root_dir))
    task_type = args.task_type
    exp_id = args.exp_id
    syn_model = args.syn_model

    bool_custom = True if args.custom_setting else False
    bool_savefig = True if args.save_fig else False

    img_output_dir = ""
    if bool_savefig:
        img_output_dir = os.path.join(syn_root_dir, "images")
        if not os.path.exists(img_output_dir):
            os.makedirs(img_output_dir)

    report_output_dir = os.path.join(syn_root_dir, "reports")
    if not os.path.exists(report_output_dir):
        os.makedirs(report_output_dir)

    ### tabular data configs
    real_train_df = pd.read_csv(os.path.join(root_dir, args.real_train))
    real_test_df = pd.read_csv(os.path.join(root_dir, args.real_test))
    syn_train_df = pd.read_csv(os.path.join(syn_root_dir, args.syn_train))

    if not args.data_config:
        target_col = args.target
        primary_key = args.primary_key
    else:
        data_config_path = args.data_config
        assert os.path.exists(data_config_path), f"Can't find the data config json file: {data_config_path}."
        assert data_config_path[-5:] == ".json", f"{data_config_path} must be a json file!"

        with open(data_config_path, "r") as f:
            data_config_dict = json.load(f)

        target_col = data_config_dict["target"]
        primary_key = data_config_dict["primary_key"]
        
    if bool_savefig:
        get_stat_images(
            data_df=real_train_df,
            target_col=target_col,
            data_name="Real_data",
            output_dir=img_output_dir,
        )

        get_stat_images(
            data_df=syn_train_df,
            target_col=target_col,
            data_name=f"SDMetrics_{syn_model}",
            output_dir=img_output_dir,
        )

    stat_metrics, report = get_stat_metrics(real_train_df, syn_train_df, primary_key)
    _, _ = get_report_figs(
        report, save=bool_savefig, savepath=img_output_dir, syn_model=syn_model
    )

    report_cols = [
        "dataset",
        "task_type",
        "exp_id",
        "output_dir",
        "real_data_csv",
        "synth_model",
        "bool_custom",
        "KS_min",
        "KS_max",
        "KS_avg",
        "TV_min",
        "TV_max",
        "TV_avg",
        "ColumnShape",
        "CorrSim_min",
        "CorrSim_max",
        "CorrSim_avg",
        "CtinSim_min",
        "CtinSim_max",
        "CtinSim_avg",
        "ColumnPairTrends",
        "Overall_score",
    ]

    report_data = [
        dataset_name,
        task_type,
        exp_id,
        output_dirname,
        args.real_train,
        syn_model,
        bool_custom,
    ]

    report_data += stat_metrics
    logging.info(report_cols)
    logging.info(report_data)

    report_df = pd.DataFrame(data=[report_data], columns=report_cols)

    csv_output_path = os.path.join(report_output_dir, f"report_stat_{syn_model}.csv")
    logging.info(
        f"Output report csv to {csv_output_path}, \nOutput shape: {report_df.shape}"
    )
    report_df.to_csv(csv_output_path, index=False)

    exp_report_df = update_exp_report(
        input_dir=report_output_dir, experiment_id=exp_id, output_dir=syn_root_dir
    )

    # meta_dict = get_metadata_dict(data_df=real_train_df, primary_key="ACCOUNTNO")


if __name__ == "__main__":
    main()
