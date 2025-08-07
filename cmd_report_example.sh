### regression task
## get stat similarity report
python report.py --root_dir "data_example/" \
                --output_dir "data_example/outputs_reg/" \
                --task_type "regression" \
                --exp_id "sample_exp_reg" \
                --syn_model "GaussianCopula" \
                --real_train "train_reg.csv" \
                --real_test "test_reg.csv" \
                --syn_train "train_reg_GaussianCopula_output.csv" \
                --data_config "data_example/data_config_reg.json" \
                --save_fig 

python report.py --root_dir "data_example/" \
                --output_dir "data_example/outputs_reg/" \
                --task_type "regression" \
                --exp_id "sample_exp_reg" \
                --syn_model "CTGAN" \
                --real_train "train_reg.csv" \
                --real_test "test_reg.csv" \
                --syn_train "train_reg_CTGAN_output.csv" \
                --data_config "data_example/data_config_reg.json" \
                --save_fig 

## get ml efficacy report
python ml_efficacy.py --root_dir "data_example/" \
            --output_dir "data_example/outputs_reg/" \
            --task_type "regression" \
            --exp_id "sample_exp_reg" \
            --syn_model "GaussianCopula" \
            --real_train "train_reg.csv" \
            --real_test "test_reg.csv" \
            --syn_train "train_reg_GaussianCopula_output.csv" \
            --train_dset "Train_reg" \
            --test_dset "Test_reg" \
            --syn_dset "Syn" \
            --data_config "data_example/data_config_reg.json" \
            --save_report 

python ml_efficacy.py --root_dir "data_example/" \
            --output_dir "data_example/outputs_reg/" \
            --task_type "regression" \
            --exp_id "sample_exp_reg" \
            --syn_model "CTGAN" \
            --real_train "train_reg.csv" \
            --real_test "test_reg.csv" \
            --syn_train "train_reg_CTGAN_output.csv" \
            --train_dset "Train_raw" \
            --test_dset "Test_raw" \
            --syn_dset "Syn" \
            --data_config "data_example/data_config_reg.json" \
            --save_report 


### classification task
## get stat similarity report
python report.py --root_dir "data_example/" \
                --output_dir "data_example/outputs_cls/" \
                --task_type "classification" \
                --exp_id "sample_exp_cls" \
                --syn_model "GaussianCopula" \
                --real_train "train_cls.csv" \
                --real_test "test_cls.csv" \
                --syn_train "train_cls_GaussianCopula_output.csv" \
                --data_config "data_example/data_config_cls.json" \
                --save_fig 

python report.py --root_dir "data_example/" \
                --output_dir "data_example/outputs_cls/" \
                --task_type "classification" \
                --exp_id "sample_exp_cls" \
                --syn_model "CTGAN" \
                --real_train "train_cls.csv" \
                --real_test "test_cls.csv" \
                --syn_train "train_cls_CTGAN_output.csv" \
                --data_config "data_example/data_config_cls.json" \
                --save_fig 

## get ml efficacy report
python ml_efficacy.py --root_dir "data_example/" \
            --output_dir "data_example/outputs_cls/" \
            --task_type "classification" \
            --exp_id "sample_exp_cls" \
            --syn_model "GaussianCopula" \
            --real_train "train_cls.csv" \
            --real_test "test_cls.csv" \
            --syn_train "train_cls_GaussianCopula_output.csv" \
            --train_dset "Train_cls" \
            --test_dset "Test_cls" \
            --syn_dset "Syn" \
            --data_config "data_example/data_config_cls.json" \
            --save_report 

python ml_efficacy.py --root_dir "data_example/" \
            --output_dir "data_example/outputs_cls/" \
            --task_type "classification" \
            --exp_id "sample_exp_cls" \
            --syn_model "CTGAN" \
            --real_train "train_cls.csv" \
            --real_test "test_cls.csv" \
            --syn_train "train_cls_CTGAN_output.csv" \
            --train_dset "Train_cls" \
            --test_dset "Test_cls" \
            --syn_dset "Syn" \
            --data_config "data_example/data_config_cls.json" \
            --save_report 


python ml_efficacy.py --root_dir "data_example/" \
            --output_dir "data_example/outputs_cls/" \
            --task_type "classification" \
            --exp_id "sample_exp_cls" \
            --syn_model "CTGAN" \
            --real_train "train_cls.csv" \
            --real_test "test_cls.csv" \
            --real_test_bal "test_cls.csv" \
            --syn_train "train_cls_CTGAN_output.csv" \
            --train_dset "Train_cls" \
            --test_dset "Test_cls" \
            --test_bal_dset "Test_bal" \
            --syn_dset "Syn" \
            --data_config "data_example/data_config_cls.json" \
            --save_report 
