## Classification Exp. 01
### set config for sythetic model
EXP_ID="cls_h01"

IN_CSV_PATH='data/house_salecondition/train_v1.csv'
OUT_FOLDER='data/house_salecondition/syn_data_output_v1/'
PRIMARY_KEY='Id'
OUTPUT_ROWS=1000

echo "Model GaussianCopula Exp. Start ..."
for SYN_MODEL in "GaussianCopula" "CTGAN" "CopulaGAN" "TVAE"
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
