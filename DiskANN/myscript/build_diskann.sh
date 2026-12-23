for data in 'openai'
do
  ./build/apps/build_disk_index --data_type float --dist_fn l2 --data_path /mnt/nvme/${data}/${data}_base.bin --index_path_prefix /mnt/nvme/${data}/diskann_${data} -R 64 -L 100 -B 3 -M 100
done