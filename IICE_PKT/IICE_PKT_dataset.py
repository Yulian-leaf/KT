from torch.utils.data import Dataset, DataLoader
import torch
import pandas as pd
from tqdm import tqdm

class IICE_PKT_Dataset(Dataset):
    def __init__(self, file_path):
        """
        初始化数据集，从文件读取数据。
        参数:
        file_path (str): 数据文件的路径
        """
        df = pd.read_pickle(file_path)
        self.data = []
        self.keys = []
        for _, row in tqdm(df.iterrows(),"loading data..."):
            student_id = row['student_id'] # str
            problem_proj_id = row['problem_proj_id'] # 200 * tensor[] 
            problem_pebg_emb = row['problem_pebg_emb'] # 200 * tensor[128]
            topic_emb = row['topic_emb'] # 200 * tensor[768]
            code_emb = row['code_emb'] # 200 * tensor[768]
            mask = row['mask']  # 200 * tensor[] bool
            score = row['score'] # 200 * tensor[] 
            self.keys.append(student_id)
            self.data.append((problem_proj_id, problem_pebg_emb, topic_emb, code_emb,  mask, score))

    def __getitem__(self, index):
        """
        获取指定索引的数据。

        参数:
        index (int): 数据索引

        返回:
        tuple: (题目编号, 题目PEBG嵌入, 题目主题嵌入, 题目代码嵌入, 三级转一级PNN映射, 填充掩码, 分数)
        """
        # problem_proj_id, problem_pebg_emb, code_emb, mask, score = self.data[index]
        # return problem_proj_id, problem_pebg_emb, code_emb,mask, score
        return self.data[index]

    def __len__(self):
        """
        返回数据集的长度。

        返回:
        int: 数据集的长度
        """
        return len(self.data)
    # def save_to_file(self, file_path):
    #     """
    #     将数据集保存到文件。

    #     参数:
    #     file_path (str): 保存文件的路径
    #     """
    #     data_dict = {
    #         'ProblemID': [],
    #         'prompt-embedding': [],
    #         'code_emb': [],
    #         'ProblemCP': [],
    #         'Score': []
    #     }
    #     for category, emb1, emb2, emb3, label in self.data:
    #         data_dict['ProblemID'].append(category)
    #         data_dict['prompt-embedding'].append(emb1)
    #         data_dict['code_emb'].append(emb2)
    #         data_dict['ProblemCP'].append(emb3)
    #         data_dict['Score'].append(label)
    #     pd.DataFrame(data_dict).to_pickle(file_path)


class IICE_PKT_Dataset2(Dataset):
    def __init__(self, file_path):
        """
        初始化数据集，从文件读取数据。
        参数:
        file_path (str): 数据文件的路径
        """
        df = pd.read_pickle(file_path)
        self.data = []
        self.keys = []
        for _, row in tqdm(df.iterrows(),"loading data..."):
            # 'student_id': student_id,
            #         'problem_proj_id': problem_proj_id_seq,
            #         'problem_pebg_emb': problem_pebg_emb,
            #         'finalOut': finalOut,
            #         'score': score,
            #         'mask' : masks,
            #         'score': score
            student_id = row['student_id'] # str
            problem_proj_id = row['problem_proj_id'] # 200 * tensor[] 
            problem_pebg_emb = row['problem_pebg_emb'] # 200 * tensor[128]
            finalOut = row['finalOut'] # 200 * tensor[768]
            mask = row['mask']  # 200 * tensor[] bool
            score = row['score'] # 200 * tensor[] 
            self.keys.append(student_id)
            self.data.append((problem_proj_id, problem_pebg_emb, finalOut, mask, score))

    def __getitem__(self, index):
        """
        获取指定索引的数据。

        参数:
        index (int): 数据索引

        返回:
        tuple: (题目编号, 题目PEBG嵌入, 三级转一级PNN映射, 填充掩码, 分数)
        """
        problem_proj_id, problem_pebg_emb, finalOut, mask, score = self.data[index]
        return problem_proj_id, problem_pebg_emb, finalOut, mask, score

    def __len__(self):
        """
        返回数据集的长度。

        返回:
        int: 数据集的长度
        """
        return len(self.data)
    # def save_to_file(self, file   
