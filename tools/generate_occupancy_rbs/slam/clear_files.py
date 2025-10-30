# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, argparse, pickle, copy
import numpy as np

import multiprocessing

from collections import Counter
from datetime import datetime

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Refine and Project Lidar GTs of Lane",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument( # /mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/backups/raw_data_invs_slam_v0.0.3
        "--data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/dms/data/dms-bboxes", help=""
    )

    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=24, help="number of processing"
    )
    return parser.parse_args()

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def process(proc_ordinal, args, file_paths):
    """"""
    for file_path in tqdm.tqdm(file_paths):
        if os.path.exists(file_path):
            shutil.rmtree(file_path)
    return


def main(args):
    """"""
    # parse moment ids
    #------------------------------------------
    file_paths = glob.glob(os.path.join(args.data_dir, "*"))
    print("--- number of images: {}".format(len(file_paths)))

    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(file_paths) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            file_paths_split = file_paths[i*split: (i+1)*split]
        else:
            file_paths_split = file_paths[i*split:]
        p = multiprocessing.Process(
            target=process,
            args=(i, args, file_paths_split))
        p.start()
        print(f"ID of process p{i}: {p.pid}, {len(file_paths_split)}")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())