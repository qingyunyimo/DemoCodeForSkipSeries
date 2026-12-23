for data in 'bigcode'
do
  ./build/apps/build_pq --data_type float --dist_fn l2 --data_path /mnt/nvm_data/guest04_data/bigdata/${data}/diskann_${data}_512d_data.bin --index_path_prefix /mnt/nvm_data/guest04_data/bigdata/${data}/diskann_${data}_navi_512 -R 64 -L 200 -B 3 -M 100 --PQ_chunks 128
done