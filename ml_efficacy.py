"""
ML Efficacy Functions and Tools for Given Real and Syn. Tabular Data for Synthetic Data Experiments
"""
import argparse
import json
import logging
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from sklearn.svm import SVC
from sklearn.svm import SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import classification_report

import xgboost as xgb
from helpers import get_categ_col_val_map_dict, preprocess_df_to_ohe
from helpers import get_normalized_arr, update_col_categorical_to_int
from report import update_exp_report

import logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s-%(levelname)s: %(message)s")

def reg_exp(model, train_X, train_Y, test_X, test_Y):
    if model == "SVM":
        reg = SVR().fit(train_X, train_Y)
    elif model == "Ridge":
        reg = Ridge(alpha=0.1).fit(train_X, train_Y)
    elif model == "MLP":
        reg = MLPRegressor(random_state=10, max_iter=500).fit(train_X, train_Y)
    else:
        return []

    r2_train = reg.score(train_X, train_Y)
    r2_test = reg.score(test_X, test_Y)

    train_y_true = train_Y
    train_y_pred = reg.predict(train_X)
    mse_train = mean_squared_error(train_y_true, train_y_pred)

    test_y_true = test_Y
    test_y_pred = reg.predict(test_X)
    mse_test = mean_squared_error(test_y_true, test_y_pred)

    return [mse_train, r2_train, mse_test, r2_test]

def cls_exp(model, train_X, train_Y, test_X, test_Y, test_bal_X=[], test_bal_Y=[], bool_binary=False):
    if model == "SVM":
        clf = SVC()
    elif model == "XGBoost":
        clf = xgb.XGBClassifier()
    elif model == "MLP":
        clf = MLPClassifier(random_state=10, max_iter=500)
    else:
        return []
    
    clf.fit(train_X, train_Y)

    train_y_true = train_Y
    train_y_pred = clf.predict(train_X)

    test_y_true = test_Y
    test_y_pred = clf.predict(test_X)

    train_cr = classification_report(train_y_true, train_y_pred, output_dict=True)
    acc_train = train_cr['accuracy']
    p_train =  train_cr['macro avg']['precision']
    r_train = train_cr['macro avg']['recall']
    f1_train = train_cr['macro avg']['f1-score']
    if bool_binary:
        p_train, r_train, f1_train, _ = precision_recall_fscore_support(train_y_true, train_y_pred, average="binary")

    test_cr = classification_report(test_y_true, test_y_pred, output_dict=True)
    acc_test = test_cr['accuracy']
    p_test =  test_cr['macro avg']['precision']
    r_test = test_cr['macro avg']['recall']
    f1_test = test_cr['macro avg']['f1-score']
    if bool_binary:
        p_test, r_test, f1_test, _ = precision_recall_fscore_support(test_y_true, test_y_pred, average="binary")

    if len(test_bal_X) > 0:            
        test_bal_y_true = test_bal_Y
        test_bal_y_pred = clf.predict(test_bal_X)
        
        test_bal_cr = classification_report(test_bal_y_true, test_bal_y_pred, output_dict=True)
        acc_test_bal = test_bal_cr['accuracy']
        p_test_bal =  test_bal_cr['macro avg']['precision']
        r_test_bal = test_bal_cr['macro avg']['recall']
        f1_test_bal = test_bal_cr['macro avg']['f1-score']
        if bool_binary:
            p_test_bal, r_test_bal, f1_test_bal, _ = precision_recall_fscore_support(test_bal_y_true, test_bal_y_pred, average="binary")

        return [acc_train, p_train, r_train, f1_train, acc_test, p_test, r_test, f1_test,
                acc_test_bal, p_test_bal, r_test_bal, f1_test_bal]
    
    return [acc_train, p_train, r_train, f1_train, acc_test, p_test, r_test, f1_test]
        
def ml_efficacy(syn_model, train_df, test_df, target, train_dset, test_dset, 
                task_type="cls", test_bal_df=None, test_bal_dset="", bool_cus_syn=False, bool_binary=False):
    """Machine learning efficacy core module process input Dataframes output list of scores (type: float)
        if task type is classifcation: output accuracy, precisions, recall, f1 scores
        if task type is regression: output mean-squared error and R^2 scores

    Args:
        syn_model (str): synthetic model name e.g. CTGAN, CopulaGAN, GaussianCopula, TVAE
        train_df (DataFrame): _description_
        test_df (DataFrame): _description_
        target (str): _description_
        train_dset (str): _description_
        test_dset (str): _description_
        task_type (str): _description_. Defaults to "cls".
        test_bal_df (DataFrame, optional): _description_. Defaults to None.
        test_bal_dset (str, optional): _description_. Defaults to "".
        bool_cus_syn (bool, optional): _description_. Defaults to False.
        bool_binary (bool, optinal): set for binary classification postive performance benchmark 

    Returns:
        outputs list[float]: scores 
    """    
    
    train_X = train_df.drop(columns=[target]).values
    train_Y = train_df[[target]].values.ravel()
    
    test_X = test_df.drop(columns=[target]).values
    test_Y = test_df[[target]].values.ravel()
    
    if test_bal_dset:
        test_bal_X = test_bal_df.drop(columns=[target]).values
        test_bal_Y = test_bal_df[[target]].values.ravel()
         
    outputs = []
    logging.info(f"task_type: {task_type}")
    if bool_cus_syn:
        if syn_model != "-":
            syn_model+="-custom"
        logging.info(f"using customized syn. model: {syn_model}")

    if task_type in ["classification", "cls"]:

        for model in ["SVM", "XGBoost", "MLP"]:
            logging.info(f"{model} experiment start...")
            
            if test_bal_dset:
                output_raw = cls_exp(model, train_X, train_Y, test_X, test_Y, 
                                      test_bal_X=test_bal_X, test_bal_Y=test_bal_Y, bool_binary=bool_binary)
                output_raw = list(output_raw)
                
                logging.debug(f"{model} experiment result:")
                logging.debug("train_acc, train_precision, train_recall, train_f1-score, \
                                test_acc, test_precision, test_recall, test_f1-score, \
                                test_bal_acc, test_bal_precision, test_bal_recall, test_bal_f1-score")
                logging.debug(output_raw)
                
                outputs.append([syn_model, model, train_dset] + output_raw[:4] + [test_dset] + output_raw[4:8] + [test_bal_dset] + output_raw[8:])
            else:
                output_raw = cls_exp(model, train_X, train_Y, test_X, test_Y, bool_binary=bool_binary)
                output_raw = list(output_raw)
                
                logging.debug(f"{model} experiment result:")
                logging.debug("train_acc, train_precision, train_recall, train_f1-score, \
                       test_acc, test_precision, test_recall, test_f1-score")
                logging.debug(output_raw)
                
                outputs.append([syn_model, model, train_dset] + output_raw[:4] + [test_dset] + output_raw[4:])
    elif task_type in ["regression", "reg"]:
        train_Y = get_normalized_arr(train_Y)
        test_Y = get_normalized_arr(test_Y)

        for model in ["SVM", "Ridge", "MLP"]:
            output_raw = reg_exp(model, train_X, train_Y, test_X, test_Y)
            output_raw = list(output_raw)
            logging.debug(f"{model} experiment result:")
            logging.debug("mse_train, r2_train, mse_test, r2_test")
            logging.debug(output_raw)
            outputs.append([syn_model, model, train_dset] + output_raw[:2] + [test_dset] + output_raw[2:])
    else:
        logging.info(f"{task_type} isn't supported!")
        
    return outputs

def data_preprocess(data_all, train_raw, test_raw, syn_train_raw, target, drop_cols, test_bal=None, test_bal_dset="", mode="cls"):
    """Data Preprocess for ML model training

    Args:
        data_all (DataFrame): All datas in your train and test split
        train_raw (DataFrame): Raw data of train dataset
        test_raw (DataFrame): Raw data of test dataset
        syn_train_raw (DataFrame): Raw data of synthetic train dataset
        target (str): target in tabular dataframe
        drop_cols (list): column names to drop in data preprocessing for model trainning
        test_bal (DataFrame, optional): balanced test dataframe. Defaults to None.
        test_bal_dset (str, optional): name of balanced test dataframe. Defaults to "".
        mode (str): cls or reg, data label preprocess mode for classification or regression

    Returns:
        DataFrame: processed train df, test_df, syn_df, test_bal_df, cb_df
    """    
    
    train_Y = train_raw[[target]]
    train_raw = train_raw.drop(columns=drop_cols)

    test_Y = test_raw[[target]]
    test_raw = test_raw.drop(columns=drop_cols)

    syn_train_Y = syn_train_raw[[target]]
    syn_train_raw = syn_train_raw.drop(columns=drop_cols)

    # data_all = data_all.drop(columns=drop_cols)
    # all_df = pd.concat([data_all])
    categ_col_values_dict = get_categ_col_val_map_dict(data_all) 
    
    if mode == "cls":
        train_Y = update_col_categorical_to_int(train_Y, categ_col_values_dict, target)
        test_Y = update_col_categorical_to_int(test_Y, categ_col_values_dict, target)
        syn_train_Y = update_col_categorical_to_int(syn_train_Y, categ_col_values_dict, target)
    if mode == "reg":
        train_Y[target] = get_normalized_arr(train_Y[[target]].values.ravel())
        test_Y[target] = get_normalized_arr(test_Y[[target]].values.ravel())
        syn_train_Y[target] = get_normalized_arr(syn_train_Y[[target]].values.ravel())



    logging.info("process Real Train Feature Norm")

    train_X = preprocess_df_to_ohe(train_raw, categ_col_values_dict, norm=True, norm_type="minmax")
    # train_X = preprocess_df_to_ohe(train_raw, categ_col_values_dict, norm=True, norm_type="std")
    train_X = train_X.fillna(value=0)
    train_df = pd.concat([train_X, train_Y], axis=1)
    logging.debug(f"train_df shape: {train_df.shape}")

    logging.info("process Real Test Feature Norm")
    test_X = preprocess_df_to_ohe(test_raw, categ_col_values_dict, norm=True, norm_type="minmax")
    # test_X = preprocess_df_to_ohe(test_raw, categ_col_values_dict, norm=True, norm_type="std")
    test_X = test_X.fillna(value=0)
    test_df = pd.concat([test_X, test_Y], axis=1)
    logging.debug(f"test_df shape: {test_df.shape}")

    if test_bal_dset:
        test_bal_Y = test_bal[[target]]
        if mode == "cls":
            test_bal_Y = update_col_categorical_to_int(test_bal_Y, categ_col_values_dict, target)
        if mode == "reg":
            test_bal_Y[target] = get_normalized_arr(test_bal_Y[[target]].values.ravel())
        test_bal = test_bal.drop(columns=drop_cols)
        logging.info("process Real Test_bal Feature Norm")

        test_bal_X = preprocess_df_to_ohe(test_bal, categ_col_values_dict, norm=True, norm_type="minmax")
        # test_bal_X = preprocess_df_to_ohe(test_bal, categ_col_values_dict, norm=True, norm_type="std")
        test_bal_X = test_bal_X.fillna(value=0)
        test_bal_df = pd.concat([test_bal_X, test_bal_Y], axis=1)
        logging.debug(f"test_bal_df shape: {test_bal_df.shape}")

    logging.info("process Synthetic Data Feature Norm")
    syn_train_X = preprocess_df_to_ohe(syn_train_raw, categ_col_values_dict, norm=True, norm_type="minmax")
    # syn_train_X = preprocess_df_to_ohe(syn_train_raw, categ_col_values_dict, norm=True, norm_type="std")
    syn_train_X = syn_train_X.fillna(value=0)
    syn_df = pd.concat([syn_train_X, syn_train_Y], axis=1)
    logging.debug(f"syn_df shape {syn_df.shape}")

    logging.info("process Real+Syn. Combined Data")
    cb_train_X = pd.concat([train_X, syn_train_X])
    cb_train_Y = pd.concat([train_Y, syn_train_Y])
    cb_df = pd.concat([cb_train_X, cb_train_Y], axis=1)
    logging.debug(f"cb_df shape {cb_df.shape}")

    if test_bal_dset:
        return  train_df, test_df, syn_df, test_bal_df, cb_df
    return  train_df, test_df, syn_df, None, cb_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="data/")
    parser.add_argument("--output_dir", type=str, default="data/syn_data_output_v1/")
    parser.add_argument("--task_type", type=str, default="classification")
    parser.add_argument("--binary", action="store_true", 
                        help="set to get binary classification - positive case of precision, recall and f1-score values")

    parser.add_argument("--exp_id", type=str, default="reg_01")

    parser.add_argument("--syn_model", type=str, default="GaussianCopula", help="sythetic model type")
    parser.add_argument("--custom_setting",action="store_true",help="set for cunstom setting in Synthetic Model")

    parser.add_argument("--real_train", type=str,default="train.csv", help="real training data csv file path")
    parser.add_argument("--real_test", type=str,default="test.csv", help="real testing data csv file path")
    parser.add_argument("--real_test_bal", type=str, default=None, help="set real balanced testing data csv file path")
    parser.add_argument("--syn_train", type=str,default="syn_train.csv", help="synthetic data csv file path")
    # parser.add_argument("--primary_key", type=str, default="ID", help="primary key in your tabular data")
    # parser.add_argument("--target",type=str, default="Target", help="target column name in your tabular data")
    parser.add_argument("--data_config", type=str, default=None, help="path to the data config json file")
    parser.add_argument("--save_report", action="store_true", help="set for save report csv")


    parser.add_argument("--train_dset", type=str, default="Train", help="set Name of Trainning Dataset")
    parser.add_argument("--test_dset", type=str, default="Test", help="set Name of Testing Dataset")
    parser.add_argument("--test_bal_dset", type=str, default="Test_Bal", help="set Name of Balanced Testing Dataset")
    parser.add_argument("--syn_dset", type=str, default="Syn", help="set Name of Synthetic Dataset")
    parser.add_argument("--cb_dset", type=str, default="Syn+Train", help="set Name of Combined Train+Syn Dataset")

    args = parser.parse_args()

    data_config_path = args.data_config
    assert os.path.exists(data_config_path), f"Can't find the data config json file: {data_config_path}."
    assert data_config_path[-5:] == ".json", f"{data_config_path} must be a json file!"

    with open(data_config_path, "r") as f:
        data_config_dict = json.load(f)
    
    primary_key = data_config_dict["primary_key"]
    target = data_config_dict["target"]
    drop_cols = data_config_dict["drop_cols"]
    
    """ example of data_config_dict 
    {
	"primary_key":"Id",
	"target": "SalePrice",
	"drop_cols": ["MasVnrType", "Foundation", "ExterCond", "BsmtFinSF2", "Condition1", 
		"WoodDeckSF", "Condition2", "3SsnPorch", "BsmtExposure", "BsmtUnfSF", "BsmtCond"]
    }
    """
    save_output=False
    if args.save_report:
        save_output = True
    
    bool_cus_syn = False
    if args.custom_setting:
        bool_cus_syn = True

    bool_binary=False
    if args.binary:
        bool_binary=True

    train_raw = pd.read_csv(os.path.join(args.root_dir, args.real_train))
    test_raw = pd.read_csv(os.path.join(args.root_dir, args.real_test))
    syn_train_raw = pd.read_csv(os.path.join(args.output_dir, args.syn_train))

    data_all = pd.concat([train_raw, test_raw, syn_train_raw])

    cb_dset = args.syn_dset+"+"+args.train_dset

    if args.task_type == "classification":
        if not args.real_test_bal:
            report_cols = ["Synthetic Model", "ML Model", 
                            "Train Data", "train_acc", "train_precision", "train_recall", "train_f1-score",
                            "Test Data", "test_acc", "test_precision", "test_recall", "test_f1-score"]
            train_df, test_df, syn_df, _, cb_df = data_preprocess(data_all, train_raw, test_raw, syn_train_raw, 
                                                                  target, drop_cols, mode="cls")
            outputs_1 = ml_efficacy("-", train_df, test_df, target, args.train_dset, args.test_dset, 
                                    task_type="cls", bool_binary=bool_binary) # RealData result

            outputs_2 = ml_efficacy(args.syn_model, syn_df, test_df, target, args.syn_dset, args.test_dset, 
                                    task_type="cls", bool_binary=bool_binary) # SynData result
            
            outputs_3 = ml_efficacy(args.syn_model, cb_df, test_df, target, cb_dset, args.test_dset, 
                                    task_type="cls", bool_binary=bool_binary) # Syn+RealData result

        else:
            report_cols = ["Synthetic Model", "ML Model", 
                            "Train Data", "train_acc", "train_precision", "train_recall", "train_f1-score",
                            "Test Data", "test_acc", "test_precision", "test_recall", "test_f1-score", 
                            "Test Balanced Data", "test_bal_acc", "test_bal_precision", "test_bal_recall", "test_bal_f1-score"]

            test_bal = pd.read_csv(os.path.join(args.root_dir, args.real_test_bal))

            train_df, test_df, syn_df, test_bal_df, cb_df = data_preprocess(data_all, train_raw, test_raw, syn_train_raw, 
                                                                            target, drop_cols, 
                                                                            test_bal=test_bal, 
                                                                            test_bal_dset=args.test_bal_dset, mode="cls")
            # RealData result
            outputs_1 = ml_efficacy("-", train_df, test_df, target, args.train_dset, args.test_dset, task_type="cls", 
                                    test_bal_df=test_bal_df, test_bal_dset=args.test_bal_dset, bool_binary=bool_binary)
            # SynData result
            outputs_2 = ml_efficacy(args.syn_model, syn_df, test_df, target, args.syn_dset, args.test_dset, task_type="cls", 
                                    test_bal_df=test_bal_df, test_bal_dset=args.test_bal_dset, bool_binary=bool_binary)
            # Syn+RealData result
            outputs_3 = ml_efficacy(args.syn_model, cb_df, test_df, target, cb_dset, args.test_dset, task_type="cls", 
                                    test_bal_df=test_bal_df, test_bal_dset=args.test_bal_dset, bool_binary=bool_binary)

        outputs = outputs_1+outputs_2+outputs_3
        # outputs = outputs_1+outputs_3

        # logging.info(f"{REPORT_COLS}")
        logging.info(f"Num Output Tabular Columns: {len(report_cols)}")
        
        report_df = pd.DataFrame(data=outputs, columns=report_cols)
        report_df = report_df.sort_values(["Synthetic Model", "ML Model"])
        logging.debug(report_df.head())

        if save_output:
            report_raw_dir = os.path.join(args.output_dir, "reports")
            if not os.path.exists(report_raw_dir):
                os.makedirs(report_raw_dir)
            report_df.to_csv(os.path.join(report_raw_dir, f"report_ml_{args.syn_model}.csv"),index=False)
            update_exp_report(input_dir=report_raw_dir,
                              experiment_id=args.exp_id,
                              output_dir=os.path.join(args.output_dir),
                              report_type="ml")
        
    elif args.task_type == "regression":

        train_df, test_df, syn_df, _, cb_df = data_preprocess(data_all, train_raw, test_raw, syn_train_raw, target, drop_cols, mode="reg")
        report_cols = ["Synthetic Model", "ML Model", "Train Data", "MSE on train", 
                        "R^2 on train", "Test Data", "MSE on test", "R^2 on test"]

        
        outputs_1 = ml_efficacy("-", train_df, test_df, target, args.train_dset, args.test_dset, 
                                task_type="reg", bool_cus_syn=bool_cus_syn)  # RealData result
        outputs_2 = ml_efficacy(args.syn_model, syn_df, test_df, target, args.syn_dset, args.test_dset, 
                                task_type="reg", bool_cus_syn=bool_cus_syn)  # SynData result
        outputs_3 = ml_efficacy(args.syn_model, cb_df, test_df, target, cb_dset, args.test_dset, 
                                task_type="reg", bool_cus_syn=bool_cus_syn)  # Syn+RealData result
        
        outputs = outputs_1+outputs_2+outputs_3

        # logging.info(f"{REPORT_COLS}")
        logging.info(f"Num Output Tabular Columns: {len(report_cols)}")
        
        report_df = pd.DataFrame(data=outputs, columns=report_cols)
        report_df = report_df.sort_values(["Synthetic Model", "ML Model"])
        logging.debug(report_df.head())

        if save_output:
            report_raw_dir = os.path.join(args.output_dir, "reports")
            if not os.path.exists(report_raw_dir):
                os.makedirs(report_raw_dir)
            report_df.to_csv(os.path.join(report_raw_dir, f"report_ml_{args.syn_model}.csv"), index=False)
            update_exp_report(input_dir=report_raw_dir,
                              experiment_id=args.exp_id,
                              output_dir=os.path.join(args.output_dir),
                              report_type="ml")

    else:
        logging.info(f"Unknown task type {args.task_type}")

    # print()

if __name__ == "__main__":
    main()