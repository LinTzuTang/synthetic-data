## Regression Exp. 01c
### set config for sythetic model
IN_CSV_PATH='data/house_price/train_v1.csv'
OUT_FOLDER='data/house_price/syn_data_output_v1-c/'
PRIMARY_KEY='Id'
OUTPUT_ROWS=1000

# ## Synth. data by CTGAN
python synth_data.py --synth_model CTGAN  \
                    --input_path $IN_CSV_PATH  \
                    --output_dir $OUT_FOLDER  \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --custom_setting \
                    --gen_dim 256 256 256 \
                    --dis_dim 256 256 256 \
                    --epochs 500 \
                    --batch_size 100 \
                    --save_model 

# ## Synth. data by CopulaGAN
python synth_data.py --synth_model CopulaGAN \
                    --input_path $IN_CSV_PATH  \
                    --output_dir $OUT_FOLDER  \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --custom_setting \
                    --gen_dim 256 256 256 \
                    --dis_dim 256 256 256 \
                    --epochs 500 \
                    --batch_size 100 \
                    --save_model 

# ## Synth. data by TVAE
python synth_data.py --synth_model TVAE \
                    --input_path $IN_CSV_PATH  \
                    --output_dir $OUT_FOLDER  \
                    --primary_key $PRIMARY_KEY  \
                    --num_rows $OUTPUT_ROWS \
                    --save_output \
                    --custom_setting \
                    --gen_dim 256 256 256 \
                    --dis_dim 256 256 256 \
                    --epochs 500 \
                    --batch_size 100 \
                    --save_model 
