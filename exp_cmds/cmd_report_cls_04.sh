ROOT_DIR="data/medical_sepsis/"
OUT_DIR="data/medical_sepsis/syn_data_output_bal_v3/"
TASK_TYPE="classification"
EXP_ID="cls_04"
# SYN_MODEL="TVAE"
R_TRAIN_CSV="sepsis_train_bal_v3.csv"
R_TEST_CSV="sepsis_test_raw.csv"
R_TEST_BAL_CSV="sepsis_test_bal.csv"
# S_TRAIN_CSV="sepsis_train_raw_CopulaGAN_output.csv"
PRIMARY_KEY="ACCOUNTNO"
TARGET="SEPSIS"

# echo $S_TRAIN_CSV

# SYN_MODEL_LIST=('GaussianCopula' 'CTGAN' 'CopulaGAN' 'TVAE')

for SYN_MODEL in "GaussianCopula" "CTGAN" "CopulaGAN" "TVAE"
do
    # SYN_MODEL=$S_MODEL
    S_TRAIN_CSV="sepsis_train_bal_v3_"$SYN_MODEL"_output.csv"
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

