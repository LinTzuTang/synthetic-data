ROOT_DIR="data/house_salecondition/"
OUT_DIR="data/house_salecondition/syn_data_output_v1/"
TASK_TYPE="classification"
EXP_ID="cls_h01"
# SYN_MODEL="TVAE"
R_TRAIN_CSV="train_v1.csv"
R_TEST_CSV="test_v1.csv"
# S_TRAIN_CSV="sepsis_train_raw_CopulaGAN_output.csv"
DATA_CONFIG=$ROOT_DIR"data_config.json"

TRAIN_DSET="Train_v1"
TEST_DSET="Test_v1"
SYN_DSET="Syn"

echo $EXP_ID

EXP_ID="cls_h01"

IN_CSV_PATH='data/house_salecondition/train_v1.csv'
OUT_FOLDER='data/house_salecondition/syn_data_output_v1/'
PRIMARY_KEY='Id'
OUTPUT_ROWS=2000

for SYN_MODEL in "TVAE"
do
echo "Model "$SYN_MODEL" Exp. Start ..."
python synth_data.py --synth_model $SYN_MODEL \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 
done 


echo "Statistic Attributes Similarity Report"
for SYN_MODEL in "TVAE"
do
    S_TRAIN_CSV="train_v1_"$SYN_MODEL"_output.csv"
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
                 --data_config $DATA_CONFIG \
                 --save_fig 
done

# --custom_setting 

for SYN_MODEL in "TVAE"
do
    # SYN_MODEL=$S_MODEL
    S_TRAIN_CSV="train_v1_"$SYN_MODEL"_output.csv"
    echo $SYN_MODEL
    echo $S_TRAIN_CSV

    # gen report
    python ml_efficacy.py --root_dir $ROOT_DIR \
                 --output_dir $OUT_DIR \
                 --task_type $TASK_TYPE \
                 --exp_id $EXP_ID \
                 --syn_model $SYN_MODEL \
                 --real_train $R_TRAIN_CSV \
                 --real_test $R_TEST_CSV \
                 --syn_train $S_TRAIN_CSV \
                 --train_dset $TRAIN_DSET \
                 --test_dset $TEST_DSET \
                 --syn_dset $SYN_DSET \
                 --data_config $DATA_CONFIG \
                 --save_report 

done
