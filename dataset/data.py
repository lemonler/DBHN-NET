import json
import os
import numpy as np
from random import shuffle
from torch.utils.data import Dataset, DataLoader
import random
import soundfile as sf
import librosa as lib
from utils.util import BatchInfo, pad_to_longest, logger_print, ToTensor

class InstanceDataset(Dataset):
    def __init__(self,
                 mix_file_path,
                 target_file_path,
                 #jia
                 mix_json_path,
                 batch_size,
                 is_shuffle,
                 is_variance_norm,
                 is_chunk,
                 chunk_length,
                 sr,
                 ):
        super(InstanceDataset, self).__init__()
        self.mix_file_path = mix_file_path
        self.target_file_path = target_file_path
        self.mix_json_path = mix_json_path
        self.batch_size = batch_size
        self.is_shuffle = is_shuffle
        self.is_variance_norm = is_variance_norm
        self.is_chunk = is_chunk
        self.chunk_length = chunk_length
        self.sr = sr

        with open(mix_json_path, "r") as f:
            mix_json_list = json.load(f)
        # sort
        mix_json_list.sort()
        if is_shuffle:
            random.seed(1234)  # fixed for reproducibility
            shuffle(mix_json_list)
            # the first type
            # mix_json_list, target_json_list = zip(*zipped_list)  # mix_json_list and target_json_list are tuple type

        mix_minibatch = []
        start = 0
        while True:
        #计算当前批次的结束索引，取 mix_json_list 的长度和 start+batch_size 中的较小值。这是为了确保不会超出列表的范围。
            end = min(len(mix_json_list), start+batch_size)
            mix_minibatch.append(mix_json_list[start:end])#将当前批次的数据切片并添加到 mix_minibatch 中
            start = end
            if end == len(mix_json_list):
                break
        self.mix_minibatch = mix_minibatch
        self.length = len(mix_minibatch)

    def __len__(self):
        return self.length

    def __getitem__(self, index):#用于根据给定的索引获取数据集中指定位置的数据。以下是每一行的详细解释：
        mix_minibatch_list = self.mix_minibatch[index]#从 self.mix_minibatch 列表中获取给定索引值所对应的混合音频文件列表。
        mix_wav_list, target_wav_list, wav_len_list = [], [], []#创建三个空列表，用于存储读取的混合音频、目标音频和它们的长度信息。
        to_tensor = ToTensor()
        for id in range(len(mix_minibatch_list)):#遍历混合音频文件列表中的所有文件，并对它们进行处理。
            # for dns-3000
            # mix_filename = mix_minibatch_list[id]
            # file_number = mix_filename.split("_")[-1]
            # target_filename = f"clean_fileid_{file_number}"

            # for wsj0-si84
            #mix_filename = mix_minibatch_list[id]#获取当前混合音频文件的文件名。
            #target_filename = mix_filename.split("_")[0]#根据混合音频文件名获取对应的目标音频文件名。

            # for voicebank+dema
            mix_filename = mix_minibatch_list[id]#获取当前混合音频文件的文件名。
            target_filename = mix_minibatch_list[id]
            # read speech
            mix_wav, mix_sr = sf.read(os.path.join(self.mix_file_path, f"{mix_filename}.wav"))  # (L,)#读取混合音频文件，并获取音频数据和采样率。
            target_wav, tar_sr = sf.read(os.path.join(self.target_file_path, f"{target_filename}.wav"))  # (L,)#读取目标音频文件，并获取音频数据和采样率。
            if mix_sr != self.sr or tar_sr != self.sr:
                mix_wav, target_wav = lib.resample(mix_wav, mix_sr, self.sr), \
                                      lib.resample(target_wav, tar_sr, self.sr)
            if self.is_variance_norm:#检查是否进行方差归一化处理。
                c = np.sqrt(len(mix_wav) / np.sum(mix_wav ** 2.0))
                mix_wav, target_wav = mix_wav*c, target_wav*c
            if self.is_chunk and (len(mix_wav) > int(self.sr*self.chunk_length)):#检查是否需要对音频进行分段处理。
                wav_start = random.randint(0, len(mix_wav)-int(self.sr*self.chunk_length))
                mix_wav = mix_wav[wav_start:wav_start+int(self.sr*self.chunk_length)]
                target_wav = target_wav[wav_start:wav_start+int(self.sr*self.chunk_length)]
            mix_wav_list.append(to_tensor(mix_wav))
            target_wav_list.append(to_tensor(target_wav))
            wav_len_list.append(len(mix_wav))
        return mix_wav_list, target_wav_list, wav_len_list

    @staticmethod
    def check_align(mix_list, target_list):
        logger_print("checking.................")
        is_ok = 1
        mix_error_list, target_error_list = [], []
        for i in range(len(mix_list)):
            extracted_filename_from_mix = "_".join(mix_list[i].split("_")[:-1])
            extracted_filename_from_target = "_".join(target_list[i].split("_")[:-1])
            if extracted_filename_from_mix != extracted_filename_from_target:
                is_ok = 0
                mix_error_list.append(extracted_filename_from_mix)
                target_error_list.append(extracted_filename_from_target)
        if is_ok == 0:
            for i in range(min(len(mix_error_list), len(target_error_list))):
                print("mix_file_name:{}, target_file_name:{}".format(mix_error_list[i],
                                                                     target_error_list[i]))
            raise Exception("Datasets between mix and target are not aligned!")
        else:
            logger_print("checking finished..............")

class InstanceDataloader(object):
    def __init__(self,
                 data_set,
                 num_workers,
                 pin_memory,
                 drop_last,
                 shuffle,
                 ):
        self.data_set = data_set
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.shuffle = shuffle

        self.data_loader = DataLoader(dataset=data_set,
                                      num_workers=num_workers,
                                      pin_memory=pin_memory,
                                      drop_last=drop_last,
                                      shuffle=shuffle,
                                      collate_fn=self.collate_fn,
                                      batch_size=1
                                      )
    @staticmethod
    def collate_fn(batch):
        feats, labels, frame_mask_list = pad_to_longest(batch)
        return BatchInfo(feats, labels, frame_mask_list)

    def get_data_loader(self):
        return self.data_loader
