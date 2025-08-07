## Train Synth. data model then generate 1000 rows (regression task)
python synth_data.py --synth_model "GaussianCopula" \
                    --input_path "data_example/train_reg.csv" \
                    --output_dir "data_example/outputs_reg/" \
                    --primary_key "Id"  \
                    --num_rows 1000 \
                    --save_output \
                    --save_model


### Synthetic model with custom settings
# Train customized CTGAN Synth. data model the generate 1000 rows (regression task)
python synth_data.py --synth_model CTGAN  \
                    --input_path "data_example/train_reg.csv" \
                    --output_dir "data_example/outputs_reg/" \
                    --primary_key "Id"  \
                    --num_rows 1000 \
                    --save_output \
                    --custom_setting \
                    --gen_dim 256 256 256 \
                    --dis_dim 256 256 256 \
                    --epochs 200 \
                    --batch_size 100 \
                    --save_model


## Train Synth. data model then generate 1000 rows (classification task)
python synth_data.py --synth_model "GaussianCopula" \
                    --input_path "data_example/train_cls.csv" \
                    --output_dir "data_example/outputs_cls/" \
                    --primary_key "Id"  \
                    --num_rows 1000 \
                    --save_output \
                    --save_model

### Train Synthetic model with custom settings (classification task)
python synth_data.py --synth_model CTGAN  \
                    --input_path "data_example/train_cls.csv" \
                    --output_dir "data_example/outputs_cls/" \
                    --primary_key "Id"  \
                    --num_rows 1000 \
                    --save_output \
                    --custom_setting \
                    --gen_dim 256 256 256 \
                    --dis_dim 256 256 256 \
                    --epochs 200 \
                    --batch_size 100 --save_model

# ## Use Synth. data model generate 1000 rows for classification task
python synth_data.py --input_syn_model data_example/outputs_cls/syn_model_GaussianCopula.pkl \
                    --output_fpath data_example/outputs_cls/train_cls_GaussianCopula_output.csv \
                    --num_rows 1000 \
                    --save_output 

python synth_data.py --input_syn_model data_example/outputs_cls/syn_model_CTGAN-c.pkl \
                    --output_fpath data_example/outputs_cls/train_cls_CTGAN_output.csv \
                    --num_rows 1000 \
                    --save_output 

## sample dats with sample_condition.json select target == "Family"
python synth_data.py --input_syn_model data_example/outputs_cls/syn_model_CTGAN-c.pkl \
                    --output_fpath data_example/outputs_cls/train_cls_CTGAN_cond_sample.csv \
                    --num_rows 200 \
                    --save_output \
                    --sample_condition data_example/outputs_cls/sample_condition.json



