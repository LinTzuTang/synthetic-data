## Classification Exp. 03-c
### set config for sythetic model
EXP_ID="cls_h03-c"

IN_CSV_PATH='data/house_salecondition/train_v3.csv'
OUT_FOLDER='data/house_salecondition/syn_data_output_v3-c/'
PRIMARY_KEY='Id'
OUTPUT_ROWS=1000

echo "Model GaussianCopula Exp. Start ..."
for SYN_MODEL in "CTGAN" "CopulaGAN" "TVAE"
do
echo "Model "$SYN_MODEL" Exp. Start ..."
python synth_data.py --synth_model $SYN_MODEL \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model --custom_setting \
                    --gen_dim 256 256 256 \
                    --dis_dim 256 256 256 \
                    --epochs 500 \
                    --batch_size 100
done 
