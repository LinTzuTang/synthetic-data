"""
Tools for synthetic module
"""
import numpy as np
import pandas as pd
import pygsheets
from typing import List


def get_categ_col_val_map_dict(data_df):
    """Get categorical column value mapping dictionary
    
    Args:
        data_df (DataFrame): input DataFrame

    Returns:
        categ_col_values_dict (dict): 
            key (string) - column name in DataFrame 
            values (strings) - list of all possible values(sorted) for the column
                               set '0' for NaN data
    """    
    ## get categorical type columns
    categorical_cols = data_df.select_dtypes('object').columns
    # print(len(categorical_col), categorical_col)
    
    ## build a column values mapping dictioary
    categ_col_values_dict = {}
    for col in categorical_cols:
        tmp_values = data_df[col].fillna(value='0').values  # set '0' for NaN
        col_values_all = list(set(tmp_values))
        # if '0' not in col_values_all:                       # set '0' for NaN
        #     col_values_all.append('0')
        col_values_all = [str(c) for c in col_values_all]
        col_values_all = sorted(col_values_all)

        categ_col_values_dict[col] = col_values_all
    
    return categ_col_values_dict

def update_col_categorical_to_int(data_df, categ_col_values_dict, col):
    """update given a col. in tabular dataframe convert datatype to int numbers

    Args:
        data_df (DataFrame): _description_
        categ_col_values_dict (dict): categorical columns and values mapping dictionary in data_df
        col (str): column name in tabular data

    Returns:
        output_df: updated DataFrame for data_df
    """    
    output_df = data_df.copy()
    if col in categ_col_values_dict.keys():
        tmp_values = output_df[col].values
        # tmp_values = output_df[col].fillna(value='0').values
        str_values_arr = np.array(categ_col_values_dict[col])
        print("All Categories:", str_values_arr)
        new_data = []
        for value in tmp_values:
            new_data.append(np.where(str_values_arr == value)[0][0])
        output_df[col] = new_data

    # print("in update_col_categorical_to_int ....")
    # print("output_df head 5 is ", output_df.head())
    return output_df

def convert_to_one_hot(labels: List[int], num_classes: int):
    """convert int labels to one-hot encode format

    Args:
        labels (List[int]): list of int of multi-classification task labels
        num_classes (int): number of classes

    Returns:
        labels_one_hot: list of list(int) one-hot encode format
    """    
    
    num_labels = len(labels)
    labels_one_hot = np.zeros((num_labels, num_classes))
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot.flat[index_offset + labels] = 1
    return labels_one_hot

def get_normalized_arr(Y, norm_type="minmax"):
    max_v = Y.max()
    min_v = Y.min()
    mean_v = Y.mean()
    std_v = Y.std()

    Y_norm_minmax = (Y - float(min_v)) / float(max_v-min_v)
    Y_norm_std = (Y - float(mean_v)) / std_v

    if norm_type=="minmax":
        Y_output = Y_norm_minmax
    elif norm_type=="std":
        Y_output = Y_norm_std
    else:
        print("UNKNOWN norm_type")
        Y_output = None
        
    return Y_output

def preprocess_df_to_ohe(data_df=pd.DataFrame(), 
                         categorical_value_mapping_dict=None, 
                         norm=False, norm_type="minmax"):
    """process input dataframe and given column value mapping dict to one-hot encoding data

    Args:
        df (pandas DataFrame): input data Defaults to pd.DataFrame().
        categorical_value_mapping_dict (dict): . Defaults to None.
        norm (bool): set for do value normalization Defaults to False
        norm_type (str): normalization type min-max or std 
    """    
    def _normalize(data_df, value_cols, norm_type):
        df_norm_minmax = data_df.copy()
        df_norm_std = data_df.copy()

        for col in value_cols:
            max_v = data_df[col].max()
            min_v = data_df[col].min()
            mean_v = data_df[col].mean()
            std_v = data_df[col].std()

            df_norm_minmax[col] = (data_df[col] - float(min_v)) / float(max_v-min_v)
            df_norm_std[col] = (data_df[col] - float(mean_v)) / std_v

        
        if norm_type == "minmax":
            res_df = df_norm_minmax
        else:
            res_df = df_norm_std
        
        return res_df


    def _update_df_categorical_to_int(data_df, categ_col_values_dict):
        categorical_cols = categ_col_values_dict.keys()
        # print(categorical_cols)
        df_tmp = data_df.copy()
        select_cols = list(set(categorical_cols).intersection(set(df_tmp.columns)))
        for col in select_cols:
            tmp_values = df_tmp[col].fillna(value='0').values
            str_values_arr = np.array(categ_col_values_dict[col])
            new_data = []
            for value in tmp_values:
                new_data.append(np.where(str_values_arr == value)[0][0])
            df_tmp[col] = new_data
        return df_tmp

    def _convert_to_one_hot(labels, num_classes):
        num_labels = len(labels)
        labels_one_hot = np.zeros((num_labels, num_classes))
        index_offset = np.arange(num_labels) * num_classes
        labels_one_hot.flat[index_offset + labels] = 1
        return labels_one_hot

    def _update_df_to_ohe(data_df, categ_col_values_dict):
        categorical_cols = categ_col_values_dict.keys()
        # print(categorical_cols)
        df_tmp = data_df.copy()
        select_cols = list(set(categorical_cols).intersection(set(df_tmp.columns)))
        for col in select_cols:
            num_classes = len(categ_col_values_dict[col])
            labels_one_hot = _convert_to_one_hot(df_tmp[col].values, num_classes)
            # values_tmp = []

            new_col_names = [col+'_'+c for c in categ_col_values_dict[col]]
            new_tmp_df = pd.DataFrame(data=labels_one_hot, columns=new_col_names)
            # print(new_tmp_df.head())
            df_tmp = df_tmp.drop([col],axis=1)
            df_tmp = df_tmp.join(new_tmp_df)
        return df_tmp    
    
    
    df_copy = data_df.copy()
    if norm:
        categorical_cols = categorical_value_mapping_dict.keys()
        value_cols = [c for c in df_copy.columns if c not in categorical_cols]
        df_copy = _normalize(df_copy, value_cols, norm_type)
        
    new_df = _update_df_categorical_to_int(df_copy, categorical_value_mapping_dict)
    new_df_ohe = _update_df_to_ohe(new_df, categorical_value_mapping_dict)
    
    return new_df_ohe
    
def write_to_gsheet(data_df: pd.DataFrame(), 
                    service_file: str, 
                    sheet_fname="synthetic_data_exp", 
                    sheet_tab_title="stat_benchmark",
                    sort_by_cols=[]):
    """write data to google sheets

    Args:
        data_df (DataFrame): 
        service_file (str): service key json file path. Defaults to "".
        sheet_fname (str): google sheets name. Defaults to "synthetic_data_exp".
        sheet_tab_title (str): tab title in your google sheets. Defaults to "stat_benchmark".
        sort_by_cols (list, optional): set for sort your dataframe by pandas sort_values(). Defaults to [].
    """    
    gc = pygsheets.authorize(service_file=service_file)
    sh =  gc.open(sheet_fname)
    wks = sh.worksheet(property="title", value=sheet_tab_title)

    data_df = data_df.fillna(value="-")
    if not sort_by_cols:
        data_df = data_df.sort_values(by=sort_by_cols)
    wks.append_table(values=data_df.values.tolist())

    return