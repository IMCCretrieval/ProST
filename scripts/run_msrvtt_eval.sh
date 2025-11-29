export CUDA_VISIBLE_DEVICES=0
DATA_PATH=/home/ubuntu/Data/video-text-retrieval/MSRVTT

python -m torch.distributed.launch --nproc_per_node=1 \
    main_my.py \
    --do_eval \
    --num_thread_reader=4 \
    --batch_size_val=8 \
    --n_display=50  \
    --val_csv ${DATA_PATH}/MSRVTT_JSFUSION_test.csv \
    --data_path ${DATA_PATH}/MSRVTT_data.json \
    --features_path ${DATA_PATH}/videos_3fps_mp4 \
    --output_dir /home/ubuntu/Runs/video-text-retrieval/ProST/msrvtt/251128_recon \
    --max_words 32 \
    --max_frames 12 \
    --feature_framerate 1 \
    --sim_header seqTransf \
    --pretrained_clip_name ViT-B/32 \
    --best_ckpt_path  /home/ubuntu/Runs/video-text-retrieval/ProST/msrvtt/251128_recon/pytorch_model.bin.0

# nohup bash scripts/run_msrvtt_eval.sh > log_eval/251128_recon.log  2>&1 &
