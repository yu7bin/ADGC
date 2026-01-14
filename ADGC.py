from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np
import time
# import sklearn
from matplotlib.patches import Circle
from scipy.stats import rankdata
from scipy.stats import entropy
from scipy.spatial import distance_matrix
from scipy.spatial.distance import pdist, squareform
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import pairwise_distances
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score, adjusted_mutual_info_score
from sklearn import metrics
from matplotlib.colors import Normalize, ListedColormap
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


# 第二种分位数熵（QE）的属性数量占比，动态调整阈值θ
def compute_quantile_entropy(x, q=4):
    """计算分位数熵（无参数）"""
    quantiles = np.percentile(x, np.linspace(0, 100, q + 1))
    bins = np.digitize(x, quantiles[1:-1])
    counts = np.bincount(bins, minlength=q)
    prob = counts / len(x)
    return -np.sum(prob * np.log(prob + 1e-10))  # 防止log(0)


def dynamic_theta1(data, tau=0.65):
    """动态生成阈值θ"""
    m = data.shape[1]
    qe_list = []
    # Step 1: 计算所有属性的QE
    for i in range(m):
        x = data[:, i]
        qe = compute_quantile_entropy(x)
        qe_list.append(qe)
    # Step 2: 归一化QE
    qe_min, qe_max = np.min(qe_list), np.max(qe_list)
    qe_norm = [(qe - qe_min) / (qe_max - qe_min) for qe in qe_list]
    # Step 3: 计算高QE属性占比
    th_qe = np.quantile(qe_norm, tau)
    high_qe_count = sum(1 for qe in qe_norm if qe > th_qe)
    P = high_qe_count / m
    # Step 4: 动态调整θ
    if P > 0.5:
        theta = 0.5 + ((1 - P) / 2)
    else:
        theta = 0.5 + P / 2
    return theta


def preprocess_cones(Relation_Matrix, dist_matrix):
    """预处理所有点的粒锥成员（从远到近排序）"""
    cones = []
    for i in range(len(Relation_Matrix)):
        members = np.where(Relation_Matrix[i] == 1)[0]
        if len(members) < 2:
            cones.append(None)
            continue
        distances = dist_matrix[i, members]
        sorted_idx = np.argsort(distances)
        sorted_members = members[sorted_idx]
        cones.append(sorted_members)
    return cones


def distance_based_shrink(i, members, dist_matrix):
    """
    基于距离差值的向外扩张式自适应半径估计（无阈值，使用相对增长率趋势判断）
    """
    if members is None or len(members) < 2:
        return 0.0

    start_index = int(len(members) * 0.25)
    if start_index >= len(members) - 1:
        start_index = max(0, len(members) - 2)

    expanded_set = [members[start_index]]
    prev_avg = 0.0
    grow_count = 0
    last_ratio = None  # 记录前一次的相对增长率

    for p in members[start_index + 1:]:
        pair_dists = [dist_matrix[p, q] for q in expanded_set]
        current_avg_dist = np.mean(pair_dists)

        delta = current_avg_dist - prev_avg
        current_ratio = None
        if prev_avg != 0:
            current_ratio = delta / prev_avg

        # 判断是否满足停止条件
        if current_ratio is not None:
            if last_ratio is not None:
                if current_ratio > last_ratio:
                    grow_count += 1
                else:
                    grow_count = 0  # 增长率未加速，重置计数器

                # 连续两次增长率加速，停止扩展
                if grow_count >= 3:
                    break
            # 更新前一次的相对增长率
            last_ratio = current_ratio
        else:
            # 初始情况下prev_avg为0，无法计算比率，直接继续扩展
            pass

        expanded_set.append(p)
        prev_avg = current_avg_dist

    # 计算中心点i到扩展集合的平均距离作为半径
    radius = np.mean([dist_matrix[i, q] for q in expanded_set])
    return radius


def D_Matrix(dataset):  # 求dataset的距离矩阵
    distA = pdist(dataset, metric='euclidean')
    distB = squareform(distA)
    return distB


def compute_adaptive_radius_parallel(Relation_Matrix, dataset, n_jobs=-1):

    dist_matrix = D_Matrix(dataset)
    cones = preprocess_cones(Relation_Matrix, dist_matrix)
    radii = Parallel(n_jobs=n_jobs)(
        delayed(distance_based_shrink)(
            i, cones[i], dist_matrix
        )
        for i in range(len(dataset))
    )
    print(radii)
    return np.array(radii)


def Forward_Matrix(dataset, theta):  # 求dataset的正向粒锥关系矩阵
    N, D = dataset.shape
    Relation_Matrix = np.zeros([N, N])
    Relation_Matrix1 = np.zeros([N, N])
    # 计算每个元素的属性值大于其他元素的属性值的数量
    greater_counts = (dataset >= dataset[:, np.newaxis]).sum(axis=2)
    # 计算关系矩阵
    Relation_Matrix[greater_counts >= int(D * theta)] = 1
    # 预计算距离矩阵
    dist_matrix = distance_matrix(dataset, dataset)
    # 并行计算半径（含剪枝）
    radii = compute_adaptive_radius_parallel(Relation_Matrix, dataset)
    print(f"平均半径：{np.mean(radii):.4f}, 非零个数：{np.count_nonzero(radii)}")
    # 应用半径约束
    adjusted_matrix = Relation_Matrix.copy()
    print(adjusted_matrix)
    for i in range(N):
        members = np.where(Relation_Matrix[i] == 1)[0]
        if len(members) == 0:
            continue
        distances = dist_matrix[i, members]
        outliers = members[distances > radii[i]]

        adjusted_matrix[i, outliers] = 0
    return Relation_Matrix, adjusted_matrix


def Inverse_Matrix(dataset, theta):  # 求dataset的负向粒锥关系矩阵
    N, D = dataset.shape
    Relation_Matrix = np.zeros([N, N])
    # 计算每个元素的属性值小于其他元素的属性值的数量
    less_counts = (dataset <= dataset[:, np.newaxis]).sum(axis=2)
    # 计算关系矩阵,若满足条件一半属性优于，则满足关系
    Relation_Matrix[less_counts >= int(D * theta)] = 1
    # 预计算距离矩阵
    dist_matrix = distance_matrix(dataset, dataset)
    radii = compute_adaptive_radius_parallel(Relation_Matrix, dataset)
    print(f"平均半径：{np.mean(radii):.4f}, 非零个数：{np.count_nonzero(radii)}")
    # 应用半径约束
    adjusted_matrix = Relation_Matrix.copy()
    print(adjusted_matrix)
    for i in range(N):
        members = np.where(Relation_Matrix[i] == 1)[0]
        if len(members) == 0:
            continue
        distances = dist_matrix[i, members]
        outliers = members[distances > radii[i]]
        # print("1", outliers)
        adjusted_matrix[i, outliers] = 0
    return Relation_Matrix, adjusted_matrix


from scipy.optimize import linear_sum_assignment


def acc1(y_true, y_pred):
    """
    Calculate clustering accuracy. Require scikit-learn installed
    # Arguments
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`
    # Return
        accuracy, in [0,1]
    """
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    ind = np.array(ind).T
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size


def accuracy(labels_true, labels_pred):
    clusters = np.unique(labels_pred)
    labels_true = np.reshape(labels_true, (-1, 1))
    labels_pred = np.reshape(labels_pred, (-1, 1))
    count = []
    for c in clusters:
        idx = np.where(labels_pred == c)[0]
        labels_tmp = labels_true[idx, :].reshape(-1)
        count.append(np.bincount(labels_tmp).max())
    return np.sum(count) / labels_true.shape[0]


def get_rand_index_and_f_measure(labels_true, labels_pred, beta=1.):
    (tn, fp), (fn, tp) = pair_confusion_matrix(labels_true, labels_pred)
    ri = (tp + tn) / (tp + tn + fp + fn)
    ari = 2. * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
    p, r = tp / (tp + fp), tp / (tp + fn)
    f_beta = (1 + beta ** 2) * (p * r / ((beta ** 2) * p + r))
    return ri, ari, f_beta


def search_index(list, a):  # 查找列表对应元素的所有下标
    index = []
    for i in range(len(list)):
        if a == list[i]:
            index.append(i)
    return index


def compute_weighted_cooccurrence(S, c_extended):
    # 将结果初始化为与原矩阵相同的稀疏格式
    result = S.copy()

    # 逐行循环进行加权
    for i in range(S.shape[0]):
        # 提取第i行的稀疏数据
        row = S.getrow(i)
        # 对该行进行加权
        weighted_row = row.multiply(c_extended[i])
        # 将加权后的行放回结果矩阵
        result[i] = weighted_row
    S_weighted = result.copy()
    print(S_weighted.shape)
    # 构建带权共现相似度矩阵
    similarity_matrix = S_weighted @ S_weighted.T  # N x N 稠密相似度矩阵
    similarity_matrix = similarity_matrix.toarray()
    print(similarity_matrix.shape)

    return similarity_matrix


def cluster_dict_to_labels(clusters, N):
    labels = -np.ones(N, dtype=int)
    for cid, idxs in clusters.items():
        for idx in idxs:
            labels[idx] = cid
    return labels

def optimized_similarity(S, method='adv'):
    """
    计算相似度矩阵
    参数:
    S: 稀疏矩阵 (K×N)，粒锥覆盖矩阵
    method: 计算方法，'advantage' 或 'original'
    """
    K, N = S.shape
    # 1. 计算每个粒锥覆盖的样本数
    coverage_count = S.sum(axis=1).A.ravel()
    # 2. 构建覆盖强度矩阵A
    A = S.multiply(1 / np.sqrt(coverage_count)[:, np.newaxis])
    # 3. 根据方法选择权重计算方式
    if method == 'adv':
        # advantage方法的权重计算
        weights = np.log(coverage_count / N + 1)  # 平滑对数缩放
    elif method == 'disadv':
        # original方法的权重计算
        weights = np.log(N / coverage_count)
    else:
        raise ValueError("method参数必须是 'advantage' 或 'original'")
    # 4. 应用权重
    A_weighted = A.multiply(weights[:, np.newaxis]).todense()
    # 5. 计算共现矩阵C
    C = A_weighted.T @ A_weighted  # N×N 矩阵
    # 6. 对称归一化
    row_sums = np.sqrt(np.diag(C))
    C_norm = C / np.outer(row_sums, row_sums)
    C_norm[np.isnan(C_norm)] = 0  # 处理0除以0的情况
    # 7. 全局归一化
    S_final = (C_norm - np.min(C_norm)) / (np.max(C_norm) - np.min(C_norm))

    return S_final


def geometric_common_fusion_dense(S_adv, S_dis):
    """
    基于共同邻居的零参数融合策略（直接操作稠密矩阵）
    :param S_adv: 优势粒锥相似度矩阵 (N×N, 稠密数组)
    :param S_dis: 劣势粒锥相似度矩阵 (N×N, 稠密数组)
    """
    # --- 1. 几何平均共识 ---
    # 提取两个矩阵的上三角部分（包括对角线）
    upper1 = np.triu(S_adv)
    upper2 = np.triu(S_dis)
    # 对上三角部分进行对应点相乘
    upper_result = np.sqrt(upper1 * upper2)
    # 将对角线元素设为 1
    np.fill_diagonal(upper_result, 1)
    # 将上三角结果对称到下三角
    S_geo = upper_result + upper_result.T - np.diag(np.diag(upper_result))
    S_fused = S_geo

    return S_fused

def enhanced_center_guided_clustering(S, centers, max_iter=50, tol=1e-4):
    """
    强化聚类中心引导的分配算法
    参数:
    S: 相似度矩阵 (N x N)
    centers: 聚类中心索引列表
    max_iter: 最大迭代次数
    tol: 收敛容差
    返回:
    labels: 聚类标签 (1-based)
    """
    N = S.shape[0]
    k = len(centers)
    # 初始化标签，首先将中心标记为各自的簇
    labels = np.zeros(N, dtype=int)
    for i, center in enumerate(centers):
        labels[center] = i + 1
    # 迭代优化
    old_labels = labels.copy()
    for iter_idx in range(max_iter):
        # 计算每个簇的样本索引
        cluster_indices = {i: np.where(labels == (i + 1))[0] for i in range(k)}
        # 重新分配每个样本的标签
        for i in range(N):
            if i in centers:  # 中心保持不变
                continue
            # 计算到各中心的相似度
            center_sims = np.array([S[i, c] for c in centers])
            # 计算各簇的加权相似度
            cluster_scores = np.zeros(k)
            for j in range(k):
                cluster_points = cluster_indices[j]
                if len(cluster_points) == 0:
                    continue
                # 计算与簇内样本的平均相似度
                intra_sim = S[i, cluster_points].mean()
                # 计算中心影响因子（中心相似度的非线性变换）
                center_factor = np.exp(center_sims[j])
                # 综合得分：中心相似度、簇内相似度的乘积
                cluster_scores[j] = intra_sim * center_factor
            # 如果所有簇都为空，分配给最近的中心
            if np.sum(cluster_scores) == 0:
                new_label = np.argmax(center_sims) + 1
            else:
                new_label = np.argmax(cluster_scores) + 1
            labels[i] = new_label
        # 这里选择使用簇内相似度最高的点作为新中心
        new_centers = []
        for j in range(k):
            cluster_points = cluster_indices[j]
            if len(cluster_points) == 0:
                new_centers.append(centers[j])  # 如果簇为空，保留原中心
                continue
            # 计算簇内每个点与其他点的总相似度
            intra_similarities = np.array([S[idx, cluster_points].sum() for idx in cluster_points])
            # 选择总相似度最高的点作为新中心
            new_center_idx = cluster_points[np.argmax(intra_similarities)]
            new_centers.append(new_center_idx)
        # 检查收敛性
        if np.array_equal(labels, old_labels):
            break
        # 计算标签变化比例
        label_changes = np.sum(labels != old_labels) / N
        if label_changes < tol:
            break
        old_labels = labels.copy()
        centers = new_centers.copy()
    return labels, centers

def calculate_similarity_matrix(matrix):
    # 确保矩阵是CSR格式以支持高效行操作
    if not isinstance(matrix, csr_matrix):
        matrix = csr_matrix(matrix)
    N = matrix.shape[0]
    similarity_matrix = np.zeros((N, N))
    # 对每行提取非零元素的索引
    row_indices_list = [set(matrix.getrow(i).indices) for i in range(N)]
    # 计算Jaccard相似度
    for i in range(N):
        for j in range(i + 1, N):
            # 高效计算交集和并集
            intersection = row_indices_list[i].intersection(row_indices_list[j])
            union = row_indices_list[i].union(row_indices_list[j])
            # 避免除零错误
            if len(union) == 0:
                similarity = 0.0
            else:
                similarity = len(intersection) / len(union)
            similarity_matrix[i, j] = similarity
            similarity_matrix[j, i] = similarity

    return similarity_matrix

if __name__ == '__main__':
    file_name = "track.txt"
    data_mat = np.loadtxt(file_name, delimiter=',')
    data = data_mat[:, :-1]  # 特征
    y = data_mat[:, -1].astype(int)  # 标签
    k = len(np.unique(y))
    data = MinMaxScaler().fit_transform(data)
    N, D = data.shape
    old_time = time.time()
    theta = dynamic_theta1(data)
    dist_matrix = distance_matrix(data, data)
    DB_r_x, DB_r_x1 = Forward_Matrix(data, theta)  # 不用求取其半径r内的点，比较全部的就可以
    IDB_r_x, IDB_r_x1 = Inverse_Matrix(data, theta)
    loc = csr_matrix(DB_r_x1)  # N × N
    loc1 = csr_matrix(IDB_r_x1)  # N × N
    glo = csr_matrix(DB_r_x)  # N × N
    glo1 = csr_matrix(IDB_r_x)  # N × N
    CS = hstack([glo, glo1])
    # 修正中心性计算（关键改进点）
    centrality_global = (DB_r_x == 1).sum(axis=0) / N  # 被支配的次数（越小越核心）
    centrality_local = IDB_r_x.astype(bool).sum(axis=0) / N  # 支配邻域次数（越大越核心）
    # 直接拼接标准化后的中心性
    c_extended = np.concatenate([(1 - centrality_global), centrality_local])
    c_extended = np.tanh(c_extended)[::-1]
    # 步骤 3：CS 乘积后归一化
    juece_raw = CS.dot(c_extended)
    row_sum = CS.getnnz(axis=1)
    row_sum[row_sum == 0] = 1
    juece_data = juece_raw / row_sum
    # 按决策值降序排序所有节点的索引
    sorted_indices = np.argsort(juece_data)[::-1]
    # 初始化簇中心：选择决策值最高的节点作为第一个中心
    selected = [sorted_indices[0]]
    remaining_indices = sorted_indices[1:].copy()  # 避免修改原数组
    diff_matrix = calculate_similarity_matrix(CS)
    # 逐步选择后续中心
    for _ in range(1, k):
        if len(remaining_indices) == 0:
            break  # 防止无节点可选
        selected_features = data[selected]
        remaining_features = data[remaining_indices]
        # 3. 计算每个剩余节点到已选中心的最小距离
        min_dists = np.full(len(remaining_indices), -np.inf)
        for select in selected:
            # 获取当前中心与所有剩余节点的相似度
            sim = diff_matrix[select, remaining_indices]  # 假设这是相似度矩阵
            # 将相似度转换为距离（确保逻辑正确！）
            dists = 1 - sim
            # 更新最小距离
            min_dists = np.maximum(min_dists, dists)
        # 4. 综合权重 = 中心性得分 * 最小距离（权衡重要性与分散性）
        combined_scores = juece_data[remaining_indices] * min_dists
        # 5. 选择综合权重最高的节点
        next_idx = np.argmax(combined_scores)
        selected.append(remaining_indices[next_idx])
        # 6. 从剩余列表中移除已选节点
        remaining_indices = np.delete(remaining_indices, next_idx)

    centers = np.array(selected)
    C_adv = optimized_similarity(loc, method='adv')#上界
    C_dis = optimized_similarity(loc1, method='disadv')#下界
    fsim_mat = geometric_common_fusion_dense(C_adv, C_dis)
    #Dmatrix = squareform(pdist(data))
    labels, centers = enhanced_center_guided_clustering(fsim_mat, centers)
    print("完整聚类结果:", np.unique(labels, return_counts=True))
    label = np.array(labels)
    #acc = acc1(y, label)
    #print("acc=", acc)
    ACC = accuracy(y, label)
    ri, ari, f_beta = get_rand_index_and_f_measure(y, label, beta=1.)
    NMI = metrics.normalized_mutual_info_score(y, label)  # 标准化互信息，取值范围0到1，值越大效果越好
    FMI = fowlkes_mallows_score(y, label)
    LKXS = metrics.silhouette_score(data, label)  # 轮廓系数，数值越大越好
    CH = metrics.calinski_harabasz_score(data, label)  # CH指数，数值越大越好
    DB = metrics.davies_bouldin_score(data, label)  # DB指数，数值越小越好
    print("ACC:", '{:.4f}'.format(ACC))  # 0到1
    print("FMI:", '{:.4f}'.format(FMI))  # 0到1
    print("NMI:", '{:.4f}'.format(NMI))  # 0到1
    print("RI:", '{:.4f}'.format(ri))  # 0到1
    print("(euc)LKXS:", '{:.4f}'.format(LKXS))  # 轮廓系数，数值越大越好
    print("DB:", '{:.4f}'.format(DB))  # DB指数，数值越小越好
    print("CH:", '{:.4f}'.format(CH))  # DB指数，数值越小越好
    now_time = time.time()
    print(now_time - old_time)
