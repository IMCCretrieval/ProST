CUDA_VISIBLE_DEVICES=0,2
DATA_PATH=/home/ubuntu/Data/video-text-retrieval/MSRVTT

python -m torch.distributed.launch --nproc_per_node=2 \
main_my.py --do_train --eval_in_train --num_thread_reader=4 \
--epochs=5 --batch_size=128 --n_display=50 \
--train_csv ${DATA_PATH}/MSRVTT_train.9k.csv \
--val_csv ${DATA_PATH}/MSRVTT_JSFUSION_test.csv \
--data_path ${DATA_PATH}/MSRVTT_data.json \
--features_path ${DATA_PATH}/videos_3fps_mp4 \
--output_dir /home/ubuntu/Runs/video-text-retrieval/ProST/msrvtt/251129_recon \
--cross_num_hidden_layers 4 \
--lr 1e-4 --max_words 32 --max_frames 12 --batch_size_val 8 \
--datatype msrvtt --expand_msrvtt_sentences  \
--feature_framerate 1 --coef_lr 1e-3 \
--freeze_layer_num 0  --slice_framepos 2 \
--loose_type --linear_patch 2d --sim_header seqTransf \
--pretrained_clip_name ViT-B/32


# nohup bash scripts/run_msrvtt.sh > log_train/251129_recon.log  2>&1 &
