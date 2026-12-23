import os
from typing import Tuple
import numpy as np
import struct
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs
from tqdm import tqdm

significances = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
datasets = ['openai']
source = '/mnt/nvme/'

def to_fvecs(filename, data):
    print(f"Writing File - {filename}")
    with open(filename, 'wb') as fp:
        for y in data:
            d = struct.pack('I', len(y))
            fp.write(d)
            for x in y:
                a = struct.pack('f', x)
                fp.write(a)

def read_bin(bin_file_path: str) -> Tuple[np.ndarray, int, int]:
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

def to_bin(filename, data):
    print(f"Writing File - {filename}")
    with open(filename, 'wb') as fp:
        n_vectors = data.shape[0]
        dim = data.shape[1]
        fp.write(struct.pack('i', n_vectors))
        fp.write(struct.pack('i', dim))
        data.tofile(fp)
    fp.close()

def getEpsilon():
    for dataset in datasets:
        path = os.path.join(source, dataset)
        significance_dir = os.path.join(path, 'E/')
        os.makedirs(significance_dir, exist_ok=True)
        data_path = os.path.join(path, f'{dataset}_base.bin')
        lambda_path = os.path.join(path, 'LMD.fvecs')

        
        data, n_data, dim = read_bin(data_path)
        print(f"Dataset: {dataset}, n_data: {n_data}, dim: {dim}")
        Samp_num = min(800000, n_data)
        sampled_id = np.random.choice(n_data, Samp_num, replace=False)
        data = data[sampled_id]
        data = data - np.mean(data, axis=0)
        pca = PCA(n_components=dim)
        pca.fit(data)
        LMD = pca.explained_variance_
        to_fvecs(lambda_path, LMD[np.newaxis, :])

        data = np.dot(data, pca.components_.T)
        cum_var = np.cumsum(pca.explained_variance_ratio_)

        N, D = data.shape
        # uniformly sample N_s pairs
        #N_s = 100000
        N_s = Samp_num
        N_s = min(N_s, Samp_num)
        print(f"Uniformly sample {N_s} int pairs with range from 0 to {Samp_num-1}")
        pairs = np.random.randint(0, Samp_num, (2, N_s))

        XP0 = data[pairs[0], :]
        XP1 = data[pairs[1], :]

        # compute dis and dis' about d
        print(f"compute dis and dis' about d, d from 1 to {D}")
        DP_SQR = np.zeros((N_s, D))
        sumP = np.zeros((N_s))
        for d in tqdm(range(D)):
            sumP += (XP0[:, d] - XP1[:, d]) ** 2
            DP_SQR[:, d] = sumP * (1 / cum_var[d])
        
        # compute & save epsilons about d
        for significance in significances:
            print(f"compute epsilons (i.e. dis'2 / dis2 - 1) when significance={significance} about d, d from 1 to {D}")
            DT_SQR = DP_SQR[:, D-1]
            DP_SQR_DIF = np.sort(DP_SQR / DT_SQR[:, np.newaxis] - 1, axis=0)[::-1]
            EP = DP_SQR_DIF[int(N_s * significance),:][np.newaxis, :]
            epsilon_path = os.path.join(significance_dir, "{:.2f}".format(significance) + '.fvecs')
            to_fvecs(epsilon_path, EP)

if __name__ == "__main__":
    np.random.seed(0)
    getEpsilon()