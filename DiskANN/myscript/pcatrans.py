from fileinput import filename
import os
from typing import Tuple
from unittest import result
import numpy as np
import struct
#import faiss
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs
#source = '/home/qingyun/Datasets/'
#source = '/home/qingyun/Datasets/bigdata/'
#source = '/mnt/nvm_data/szw/bigdata/'
source = '/mnt/nvme/'
#datasets = ['openai', 'arxiv', 'gist', 'deep1M', 'msong', 'tiny5m']
#datasets = ['arxiv']
#datasets = ['cohere']
#datasets = ['bigcode', 'datacomp']
#datasets = ['anton']
#datasets = ['msmarcov21-50M']
#datasets = ['msmarco-passage-openai-ada2']
#datasets = ['argilla']
datasets = ['openai']

def to_bin(filename, data):
    print(f"Writing File - {filename}")
    with open(filename, 'wb') as fp:
        n_vectors = data.shape[0]
        dim = data.shape[1]
        fp.write(struct.pack('i', n_vectors))
        fp.write(struct.pack('i', dim))
        data.tofile(fp)
    fp.close()

def read_vectors_bin(bin_file_path: str) -> Tuple[np.ndarray, int, int]:
    """
    读取二进制格式的向量文件

    参数:
        bin_file_path: 二进制文件路径

    返回:
        vectors: 向量数据 (numpy数组)
        n_vectors: 向量数量
        dim: 向量维度
    """
    with open(bin_file_path, 'rb') as f:
        # 读取前4个字节，得到向量数量 (假设是int32)
        n_vectors_bytes = f.read(4)
        n_vectors = struct.unpack('i', n_vectors_bytes)[0]
        
        # 读取接下来4个字节，得到向量维度 (假设是int32)
        dim_bytes = f.read(4)
        dim = struct.unpack('i', dim_bytes)[0]
        
        print(f"向量数量: {n_vectors}, 维度: {dim}")
        
        # 读取剩余的向量数据
        # 计算总数据量：n_vectors * dim * 4 (假设是float32)
        total_floats = n_vectors * dim
        vectors = f.read(total_floats * 4)
        
        # 将二进制数据转换为numpy数组
        # 注意：这里假设数据是以小端字节序存储的float32
        vectors = np.frombuffer(vectors, dtype=np.float32)
        
        # 重塑数组形状
        vectors = vectors.reshape(n_vectors, dim)
    
    return vectors, n_vectors, dim

def PCATransBin(usednum=1000000):
    for dataset in datasets:
        # path
        # datasetd = 'sift1m'
        path = os.path.join(source,  dataset)
        data_path = os.path.join(path, f'{dataset}_base.bin')

        # read data vectors
        print(f"Reading {dataset} from {data_path}.")
        result, n_vectors, _ = read_vectors_bin(data_path)
        if n_vectors < usednum:
            usednum = n_vectors
        #random select usednum vectors to compute PCA
        indices = np.random.choice(result.shape[0], size=usednum, replace=False)
        sampled_result = result[indices, :]
        sampled_means = sampled_result.mean(axis=0)
        result = result - sampled_means[np.newaxis,:]
        sampled_result = sampled_result - sampled_means[np.newaxis,:]

        Dim = result.shape[1]
        principal = PCA(n_components=Dim)
        principal.fit(sampled_result)
        result = principal.transform(result)

        projection_path = os.path.join(path, '3.bin')
        transformed_path = os.path.join(path, f'3{dataset}_base.bin')
        
        to_bin(projection_path, principal.components_.T)
        to_bin(transformed_path, result) 
        
        means_path =  os.path.join(path, f'pcamean.bin') 
        to_bin(means_path, sampled_means[np.newaxis,:])

if __name__ == "__main__":
    PCATransBin(2000000)