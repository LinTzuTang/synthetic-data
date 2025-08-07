## Classification Exp. 02
### set config for sythetic model
IN_CSV_PATH='data/medical_sepsis/sepsis_train_bal_v4.csv'
OUT_FOLDER='data/medical_sepsis/syn_data_output_bal_v4/'
PRIMARY_KEY='ACCOUNTNO'
OUTPUT_ROWS=1000

echo "Model TVAE Exp. Start ..."
# ## Synth. data by TVAE
python synth_data.py --synth_model TVAE \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 


echo "Model GaussianCopula Exp. Start ..."
## Synth. data by GaussianCopula num_rows 1000
python synth_data.py --synth_model GaussianCopula \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 

echo "Model CTGAN Exp. Start ..."
# ## Synth. data by CTGAN
python synth_data.py --synth_model CTGAN  \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 

echo "Model CopulaGAN Exp. Start ..."
# ## Synth. data by CopulaGAN
python synth_data.py --synth_model CopulaGAN \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 
