ROOT_DIR="data/house_price/"
OUT_DIR="data/house_price/syn_data_output_v2/"
TASK_TYPE="regression"
EXP_ID="reg_02"
# SYN_MODEL="TVAE"
R_TRAIN_CSV="train_v2.csv"
R_TEST_CSV="test_v2.csv"
# S_TRAIN_CSV="train_v1_"$SYN_MODEL"_output.csv"
PRIMARY_KEY="Id"
TARGET="SalePrice"

# echo $S_TRAIN_CSV

# SYN_MODEL_LIST=('GaussianCopula' 'CTGAN' 'CopulaGAN' 'TVAE')

for SYN_MODEL in "GaussianCopula" "CTGAN" "CopulaGAN" "TVAE"
do
    # SYN_MODEL=$S_MODEL
    S_TRAIN_CSV="train_v2_"$SYN_MODEL"_output.csv"
    echo $SYN_MODEL
    echo $S_TRAIN_CSV

    # gen report
    python report.py --root_dir $ROOT_DIR \
                 --output_dir $OUT_DIR \
                 --task_type $TASK_TYPE \
                 --exp_id $EXP_ID \
                 --syn_model $SYN_MODEL \
                 --real_train $R_TRAIN_CSV \
                 --real_test $R_TEST_CSV \
                 --syn_train $S_TRAIN_CSV \
                 --primary_key $PRIMARY_KEY \
                 --target $TARGET \
                 --save_fig 

done

# --custom_setting 

