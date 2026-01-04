#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   StudentResponseSequence_SegmentationWithTrainingSetConstraint_Length200.py
@Time    :   2025/05/28 23:05:35
@Author  :   yangxu
@Version :   1.0
@Desc    :   基于学生作答序列的分层切分与训练集约束策略:针对已完成 10 组划分的学生作答序列数据集，需进一步实施序列切分操作。具体而言，当序列长度超过 200 时，对其进行分段处理。在此过程中，严格遵循学生级数据同质性约束：同一学生的所有切分后序列必须归属于同一训练集，以确保训练集划分的一致性。该策略通过构建学生身份 - 训练集映射关系，从数据预处理阶段阻断跨训练集的数据泄露风险，保障后续模型训练的有效性与评估结果的可靠性。
'''
import pandas as pd
def segment_student_sequences_with_group_preservation(parsed_data, dataset, n=5, max_len=200):
    """
    基于原始分组结构的学生ID序列分割函数
    功能说明：
        1. 保留原始10折分组结构（parsed_data）
        2. 对单个学生超过200条记录的序列进行分段处理
        3. 使用带后缀的SubjectID格式（如"S123_1", "S123_2"）
        4. 确保同一学生的所有分段记录归属于同一训练集
    
    参数说明：
        n (int): 目标分组数量（默认10，对应10折交叉验证）
        max_len (int): 单段序列最大长度阈值（默认200）
        parsed_data: 全局变量，原始学生ID的10折分组数据
        dataset: 全局变量，包含SubjectID列的完整数据集
    
    输出说明：
        list: 包含10个元素的列表，每个元素是带后缀的SubjectID集合
            - 例如 ['S123_1', 'S123_2', 'S456_1'] 
            - 所有分组保持原始10折划分结构
    
    数据处理流程：
        1. 遍历原始分组中的每个学生ID
        2. 对学生原始记录进行长度检测：
           - 当记录数>max_len时，按200条/段切割
           - 新生成的SubjectID格式：原始ID + 下划线 + 分段序号
        3. 将带后缀的ID按原始分组结构归入对应集合
        4. 使用set()自动去重，消除同组内重复ID
    """
    new_groups = [set() for _ in range(n)]
    idx = 0 
    
    for group in parsed_data:
        for stu in group:
            subset = dataset[dataset['SubjectID'] == stu]
            
            prev_subject_id = 0
            subjectid_appendix = []
            accumulated = 0
            
            # 生成带后缀的SubjectID
            for j in range(len(subset)):
                if prev_subject_id != subset.iloc[j].SubjectID:
                    prev_subject_id = subset.iloc[j].SubjectID
                    accumulated = 0
                    id_appendix = 1
                else:
                    accumulated += 1
                    if accumulated >= max_len:
                        id_appendix += 1
                        accumulated = 0
                subjectid_appendix.append(id_appendix)
            
            # 更新SubjectID字段（添加分段后缀）
            subset['SubjectID'] = [
                f"{subset.iloc[i].SubjectID}_{subjectid_appendix[i]}" 
                for i in range(len(subset))
            ]
        
            # 保持原有分组结构
            new_groups[idx].update(set(subset['SubjectID'].unique().tolist()))
        idx += 1
    
    return new_groups

def write2txt(filename, data):
    # 写入文件（元素用逗号分隔）
    with open(filename, "w") as f:
        for sublist in data:
            # 将子列表转换为字符串（去掉方括号和单引号）
            line = ",".join(map(str, sublist))  
            f.write(line + "\n")  # 换行分隔不同子列表



with open("./first_student_3_groups.txt", "r") as f:
    lines = f.readlines()
    parsed_data = [line.strip().split(",") for line in lines]

dataset = pd.read_pickle("../dataset/csedm/csedm_dataset.pkl")

new_groups = segment_student_sequences_with_group_preservation(parsed_data, dataset)

write2txt("./first_student_max200sequence_3groups.txt", new_groups)
