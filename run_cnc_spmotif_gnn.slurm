#!/bin/bash
#SBATCH --job-name=cnc-spmotif-spmotif_gnn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/cnc-spmotif-spmotif_gnn-%j.out
#SBATCH --error=logs/cnc-spmotif-spmotif_gnn-%j.err

module load cuda/12.4

cd "$HOME/correct-n-contrast"
source venv/bin/activate
mkdir -p logs model/spmotif/config

echo "=== train_supervised_contrast (spmotif_gnn/spmotif_gnnspmotif_gnn) ==="
echo "Started at $(date)"

python train_supervised_contrast.py \
  --dataset spmotif \
  --arch spmotif_gnn \
  --verbose \
  --max_epoch_s 100 \
  --train_encoder \
  --slice_with pred \
  --no_projection_head \
  --max_epoch 100 \
  --seed 42

#python train_supervised_contrast.py --dataset colored_mnist --train_encoder --arch cnn --data_cmap hsv --test_shift random -tc 0 1 -tc 2 3 -tc 4 5 -tc 6 7 -tc 8 9 --p_correlation 0.995 -tcr 1.0 -tcr 1.0 -tcr 1.0 -tcr 1.0 -tcr 1.0 --max_epoch_s 5 --bs_trn_s 32 --num_anchor 32 --num_positive 32 --num_negative 32 --num_negative_easy 32 --batch_factor 32 --optim sgd --lr 1e-3 --momentum 0.9 --weight_decay 1e-4 --weight_decay_c 1e-4 --target_sample_ratio 1 --temperature 0.05 --max_epoch 3 --no_projection_head --contrastive_weight 0.75 --bs_trn 32 --bs_val 32 --num_workers 0 --no_projection_head --log_loss_interval 10 --checkpoint_interval 10000 --log_visual_interval 40000 --verbose --replicate 42 --seed 42

echo "=== Finished at $(date) ==="
