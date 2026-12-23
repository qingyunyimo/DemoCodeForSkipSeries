import numpy as np
import struct
from typing import Tuple
from sklearn import datasets

source = '/mnt/nvm_data/guest04_data/bigdata/'
outsource = '/mnt/nvm_data/guest04_data/bigdata/'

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

def to_bin(filename, data):
    print(f"Writing File - {filename}")
    with open(filename, 'wb') as fp:
        n_vectors = data.shape[0]
        dim = data.shape[1]
        fp.write(struct.pack('i', n_vectors))
        fp.write(struct.pack('i', dim))
        data.tofile(fp)
    fp.close()

def Orthogonal(D):
    G = np.random.randn(D, D).astype('float32')
    Q, _ = np.linalg.qr(G)
    return Q

if __name__ == "__main__":
    datasets = ['bigcode']
    np.random.seed(0)

    for dataset in datasets:
        print(f"Randomizing - {dataset}")
        
        path = source + dataset + '/'
        filename = dataset + '_base.bin'
        queryname = dataset + '_query.bin'
        outpath = outsource + dataset + '/'

        X, _, _ = read_vectors_bin(path + filename)
        Q, _, _ = read_vectors_bin(path + queryname)

        D = X.shape[1]
        print(f"Data shape - {X.shape}", type(X[0][0]))

        P = Orthogonal(D)
        projection_filename = 'O'+ dataset + '.bin'
        to_bin(outpath + projection_filename, P)
        print(f"Orthogonal Projection Shape - {P.shape}", type(P[0][0]))

        X = np.dot(X, P)
        print(f"Result Shape - {X.shape}", type(X[0][0]))
        new_filename = f'O' + filename
        to_bin(outpath + new_filename, X)

        Q = np.dot(Q, P)
        print(f"Query Result Shape - {Q.shape}", type(Q[0][0]))
        new_queryname = f'O' + queryname
        to_bin(outpath + new_queryname, Q)