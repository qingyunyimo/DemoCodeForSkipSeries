for data in 'openai'
do
  ./build/apps/build_pq --data_type float --dist_fn l2 --data_path /mnt/nvme/LSHGraph/datasets/${data}/${data}_base.bin --index_path_prefix /mnt/nvme/LSHGraph/datasets/${data}/diskann_${data}_1536_ -R 64 -L 200 -B 3 -M 100 --PQ_chunks 1536
done