import time
import numpy as np
import struct
import os

#source = '/home/qingyun/Datasets/'
#source = '/mnt/nvm_data/guest04_data/bigdata/'
#source = '/mnt/nvme/'
source = '/mnt/nvme/LSHGraph/datasets/'
#datasets = ['openai', 'arxiv', 'gist', 'deep1M', 'msong', 'tiny5m']
#datasets = ['datacomp']
#datasets = ['openai']
datasets = ['gist']
#datasets = ['gist', 'glove2.2m', 'tiny5m']

def read_fvecs(filename, c_contiguous=True):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0))
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
    if not all(fv.view(np.int32)[:, 0] == dim):
        raise IOError("Non-uniform vector sizes in " + filename)
    fv = fv[:, 1:]
    if c_contiguous:
        fv = fv.copy()
    return fv

def fvecs_to_bin_corrected(input_file, output_file):
    """
    将fvecs格式文件转换为包含头部的bin格式
    
    bin格式规范:
    - 前4字节: 向量数量 (int)
    - 接着4字节: 向量维度 (int) 
    - 后面: n*d*4字节的浮点数数据
    """
    print(f"正在转换 {input_file} -> {output_file}")
    
    # 首先读取所有向量到内存中
    vectors_array = read_fvecs(input_file)
    n_vectors, dim = vectors_array.shape
    
    print(f"读取到 {n_vectors} 个向量，每个维度 {dim}")
    
    # 写入bin文件
    with open(output_file, 'wb') as fout:
        # 写入头部信息
        fout.write(struct.pack('i', n_vectors))  # 向量数量
        fout.write(struct.pack('i', dim))        # 向量维度
        
        # 写入向量数据
        vectors_array.tofile(fout)
    
    print(f"转换完成! 输出文件包含 {n_vectors} 个 {dim} 维向量")
    return True

def fvecs_to_bin_batch(input_file, output_file, batch_size=100000):
    """
    批量将fvecs格式文件转换为包含头部的bin格式
    """
    print(f"正在批量转换 {input_file} -> {output_file}")
    
    dim = None
    
    with open(input_file, 'rb') as fin, open(output_file, 'wb') as fout:
        # 预留空间写入头部信息
        fout.write(struct.pack('i', 0))  # 向量数量占位符
        fout.write(struct.pack('i', 0))  # 维度占位符
        
        dim_data = fin.read(4)
        dim = struct.unpack('i', dim_data)[0]
        vector_size = 4 + 4 * dim
        fin.seek(0, os.SEEK_SET)
        current_index = 0
        buffer = []
        batch_size = 100000
        start_time = time.time()
        while True:
            vector_byte = fin.read(vector_size)
            if not vector_byte:
                break
            else:
                # 跳过dim部分
                buffer.append(vector_byte[4:])
                if len(buffer) >= batch_size:
                    fout.write(b''.join(buffer))
                    buffer = []
            current_index += 1
                
            # 显示进度
            if current_index % 100000 == 0:
                #progress = (current_index / num_vectors) * 100
                #print(f"进度: {progress:.1f}% | 已处理: {current_index:,}/{num_vectors:,}", end='\r')
                elapsed = time.time() - start_time
                rate = current_index / elapsed
                print(f"已处理 {current_index} 条样本, 速率: {rate:.1f} 样本/秒")
        if buffer:  # 写入剩余的数据
            fout.write(b''.join(buffer))
        
        # 回写头部信息
        fout.seek(0)
        fout.write(struct.pack('i', current_index)) # 向量数量
        fout.write(struct.pack('i', dim))      # 维度

        
        total_time = time.time() - start_time
        print(f"完成！处理 {current_index} 条样本，耗时 {total_time:.2f} 秒")
        print(f"平均速率: {current_index/total_time:.1f} 样本/秒")
 
    return True

def read_bin_file_header_only(filename):
    """
    读取bin格式文件的头部信息
    """
    with open(filename, 'rb') as f:
        n_vectors = struct.unpack('i', f.read(4))[0]
        dim = struct.unpack('i', f.read(4))[0]
        print(f"bin文件信息: {n_vectors} 个向量，维度 {dim}")
        #读取第一个i向量数据作为示例
        first_vector = struct.unpack('f' * dim, f.read(4 * dim))
        print(f"第一个向量示例: {first_vector[:10]}...")
        #读取最后一个向量数据作为示例
        f.seek(8 + (n_vectors - 1) * dim * 4, os.SEEK_SET)
        last_vector = struct.unpack('f' * dim, f.read(4 * dim))
        print(f"最后一个向量示例: {last_vector[:10]}...")
        return n_vectors, dim
def read_fvecs_header_only(filename):
    """
    读取fvecs格式文件的头部信息
    """
    with open(filename, 'rb') as f:
        dim_data = f.read(4)
        dim = struct.unpack('i', dim_data)[0]
        vector_size = 4 + 4 * dim
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
        num_vectors = file_size // vector_size
        print(f"fvecs文件信息: {num_vectors} 个向量，维度 {dim}")
        #读取第一个向量数据作为示例
        f.seek(0, os.SEEK_SET)
        f.read(4)  # skip dim
        first_vector = struct.unpack('f' * dim, f.read(4 * dim))
        print(f"第一个向量示例: {first_vector[:10]}...")
        #读取最后一个向量数据作为示例
        f.seek((num_vectors - 1) * vector_size, os.SEEK_SET)
        f.read(4)  # skip dim
        last_vector = struct.unpack('f' * dim, f.read(4 * dim))
        print(f"最后一个向量示例: {last_vector[:10]}...")
        return num_vectors, dim    
def read_bin_file(filename):
    """
    读取包含头部的bin格式文件
    """
    with open(filename, 'rb') as f:
        # 读取头部
        n_vectors = struct.unpack('i', f.read(4))[0]
        dim = struct.unpack('i', f.read(4))[0]
        
        print(f"bin文件信息: {n_vectors} 个向量，维度 {dim}")
        
        # 读取向量数据
        vectors = np.fromfile(f, dtype=np.float32).reshape(n_vectors, dim)
        return vectors

def verify_conversion(original_fvecs, converted_bin):
    """
    验证转换是否正确
    """
    print("\n正在验证转换结果...")
    
    # 读取原始fvecs
    original_vectors = []
    with open(original_fvecs, 'rb') as fin:
        while True:
            dim_bytes = fin.read(4)
            if not dim_bytes or len(dim_bytes) < 4:
                break
            dim = struct.unpack('i', dim_bytes)[0]
            vector_bytes = fin.read(4 * dim)
            if len(vector_bytes) < 4 * dim:
                break
            vector = struct.unpack('f' * dim, vector_bytes)
            original_vectors.append(vector)
    
    original_array = np.array(original_vectors, dtype=np.float32)
    
    # 读取转换后的bin
    converted_array = read_bin_file(converted_bin)
    
    # 比较
    if (original_array.shape == converted_array.shape and 
        np.allclose(original_array, converted_array, rtol=1e-6)):
        print("✓ 转换验证成功!")
        return True
    else:
        print("✗ 转换验证失败!")
        print(f"原始数据形状: {original_array.shape}")
        print(f"转换数据形状: {converted_array.shape}")
        return False
    
def save_groundtruth_as_one_file(filename, data, distances, npts, ndims):
    """
    Save ground truth data and distances into a single binary file.

    Args:
        filename (str): Output file name.
        data (np.ndarray): ID matrix of shape (npts, ndims), dtype=int32.
        distances (np.ndarray): Distance matrix of shape (npts, ndims), dtype=float32.
        npts (int): Number of points.
        ndims (int): Number of dimensions.
    """
    with open(filename, 'wb') as writer:
        # Write the number of points and dimensions as integers
        writer.write(struct.pack('i', npts))
        writer.write(struct.pack('i', ndims))

        print(f"Saving truthset in one file (npts, dim, npts*dim id-matrix, npts*dim dist-matrix) with npts = {npts}, dim = {ndims}, size = {2 * npts * ndims * 4 + 2 * 4}B")

        # Write the ID matrix
        writer.write(data.astype(np.int32).tobytes())

        # Write the distance matrix
        writer.write(distances.astype(np.float32).tobytes())

    print("Finished writing truthset")

#上面的代码是C++代码的参考实现，用于将groundtruth数据保存为单个文件
#下面的Python代码实现了类似的功能，将groundtruth ivecs文件转换为bin格式
def fvecs_to_bin_gt_in_one_file():
    """
    Combine ground truth ID and distance files into a single binary file.
    """
    for data in datasets:
        input_gt_id = os.path.join(source, data, f"{data}_id_groundtruth.bin")  # Input file for IDs
        input_gt_dist = os.path.join(source, data, f"{data}_dist_groundtruth.bin")  # Input file for distances
        output_gt = os.path.join(source, data, f"{data}_groundtruth.bin")  # Output file

        try:
            with open(input_gt_id, 'rb') as f_id, open(input_gt_dist, 'rb') as f_dist:
                # Read header information
                npts_id = struct.unpack('i', f_id.read(4))[0]
                ndims_id = struct.unpack('i', f_id.read(4))[0]

                npts_dist = struct.unpack('i', f_dist.read(4))[0]
                ndims_dist = struct.unpack('i', f_dist.read(4))[0]

                # Validate header consistency
                if npts_id != npts_dist or ndims_id != ndims_dist:
                    raise ValueError(f"Mismatch in headers: IDs({npts_id}, {ndims_id}) vs Distances({npts_dist}, {ndims_dist})")

                print(f"Processing dataset: {data}, npts: {npts_id}, ndims: {ndims_id}")

                # Read data
                gt_ids = np.fromfile(f_id, dtype=np.int32).reshape(npts_id, ndims_id)
                gt_dists = np.fromfile(f_dist, dtype=np.float32).reshape(npts_dist, ndims_dist)

            # Save combined ground truth
            save_groundtruth_as_one_file(output_gt, gt_ids, gt_dists, npts_id, ndims_id)

        except FileNotFoundError as e:
            print(f"Error: {e}. Skipping dataset {data}.")
        except Exception as e:
            print(f"Unexpected error while processing dataset {data}: {e}")

def fvecs_to_bin_gt_in_one_file1():
    npts = 0
    ndims = 0
    for data in datasets:
        input_gt_id = os.path.join(source, data, f"{data}_1k_id_groundtruth.bin")  # 输入文件
        input_gt_dist = os.path.join(source, data, f"{data}_1k_dist_groundtruth.bin")  # 输入文件
        output_gt = os.path.join(source, data, f"{data}_1k_groundtruth.bin")    # 输出文件
    
        with open(input_gt_id, 'rb') as f_id, open(input_gt_dist, 'rb') as f_dist:
            npts = struct.unpack('i', f_id.read(4))[0]
            ndims = struct.unpack('i', f_id.read(4))[0]
            print(f"Processing dataset: {data}, npts: {npts}, ndims: {ndims}")
            vectors = np.fromfile(f_id, dtype=np.int32).reshape(npts, ndims)
            gt_ids = vectors.astype(np.int32)

            npts_dist = struct.unpack('i', f_dist.read(4))[0]
            ndims_dist = struct.unpack('i', f_dist.read(4))[0]
            assert npts == npts_dist and ndims == ndims_dist, "Mismatch in groundtruth ID and distance file headers"
            vectors_dist = np.fromfile(f_dist, dtype=np.float32).reshape(npts_dist, ndims_dist)
            gt_dists = vectors_dist.astype(np.float32)

        save_groundtruth_as_one_file(output_gt, gt_ids, gt_dists, npts, ndims)

def transgtfile():
    for data in datasets:
        #input_gt = os.path.join(source, data, f"{data}_id_groundtruth.ivecs")  # 输入文件
        #output_gt = os.path.join(source, data, f"{data}_id_groundtruth.bin")    # 输出文件
        input_gt = os.path.join(source, data, f"{data}_dist_groundtruth.fvecs")  # 输入文件
        output_gt = os.path.join(source, data, f"{data}_dist_groundtruth.bin")    # 输出文件
        fvecs_to_bin_batch(input_gt, output_gt)

# 使用示例
if __name__ == "__main__":
    ''' 
    transgtfile()
    fvecs_to_bin_gt_in_one_file()
    #print the id of first vector in cohere_id_groundtruth.bin
    
    for data in datasets:
        input_gt_id = os.path.join(source, data, f"{data}_groundtruth.bin")  # 输入文件
        with open(input_gt_id, 'rb') as f_id:
            npts = struct.unpack('i', f_id.read(4))[0]
            ndims = struct.unpack('i', f_id.read(4))[0]
            print(f"Dataset: {data}, npts: {npts}, ndims: {ndims}")
            first_vector = struct.unpack('i' * ndims, f_id.read(4 * ndims))
            print(f"First vector IDs: {first_vector}")
    '''
    
    for data in datasets:
        input_fvecs = os.path.join(source, data, f"{data}_query_sample.fvecs")  # 输入文件
        output_bin = os.path.join(source, data, f"{data}_query_sample.bin")    # 输出文件
        
        #input_fvecs = os.path.join(source, data, f"3{data}_query.fvecs")  # 输入文件 for query
        #output_bin = os.path.join(source, data, f"3{data}_query.bin")    # 输出文件 for query

        #input_fvecs = os.path.join(source, data, f"{data}_query.fvecs")  # 输入文件
        #output_bin = os.path.join(source, data, f"{data}_query.bin")    # 输出文件

        #fvecs_to_bin_corrected(input_fvecs, output_bin)
        fvecs_to_bin_batch(input_fvecs, output_bin)
        #read_bin_file_header_only(output_bin)
        #read_fvecs_header_only(input_fvecs)
    
    '''
    input_fvecs = "input.fvecs"  # 输入文件
    output_bin = "output.bin"    # 输出文件
    
    # 执行转换
    if fvecs_to_bin_corrected(input_fvecs, output_bin):
        # 验证转换
        verify_conversion(input_fvecs, output_bin)
    '''