## Regression Exp. 01
### set config for sythetic model
IN_CSV_PATH='data/house_price/train_v2.csv'
OUT_FOLDER='data/house_price/syn_data_output_v2/'
PRIMARY_KEY='Id'
OUTPUT_ROWS=1000

## Synth. data by GaussianCopula num_rows 1000
python synth_data.py --synth_model GaussianCopula \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 


# ## Synth. data by CTGAN
python synth_data.py --synth_model CTGAN  \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 

# ## Synth. data by CopulaGAN
python synth_data.py --synth_model CopulaGAN \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 

# ## Synth. data by TVAE
python synth_data.py --synth_model TVAE \
                    --input_path $IN_CSV_PATH \
                    --output_dir $OUT_FOLDER \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --save_model 