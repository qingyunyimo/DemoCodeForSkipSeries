#uncomment the following line to build in-memory data for skipdisk
data='openai'
#data prepare for pq in subpace
#./build/apps/utils/index_partition 1 ${data} /mnt/nvme/${data}/diskann /mnt/nvme/${data}/ 512
#build pq
./build/apps/build_pq --data_type float --dist_fn l2 --data_path /mnt/nvme/${data}/diskann_512d_data.bin --index_path_prefix /mnt/nvme/${data}/diskann_${data}_navi -R 64 -L 200 -B 3 -M 100 --PQ_chunks 128
#build index for skipdisk, data in disk with block, first block (page) metadata use diskann format
#./build/apps/utils/index_partition 2 ${data} /mnt/nvme/${data}/diskann /mnt/nvme/${data}/ 512
#build in-memory graph index for skipdisk 3 for SkipDiskPB, 4 for SkipDisk-Base
#./build/apps/utils/index_partition 3 ${data} /mnt/nvme/${data}/diskann /mnt/nvme/${data}/ 512
#sort data with in-degree for skipdisk, used for SkipDiskPBC
#./build/apps/utils/index_partition 6 ${data} /mnt/nvme/${data}/diskann /mnt/nvme/${data}/ 512
