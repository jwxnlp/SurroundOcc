# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, argparse, pickle, copy
import numpy as np

import multiprocessing

from collections import Counter
from datetime import datetime
from pathlib import Path

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Refine and Project Lidar GTs of Lane",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_v2", help=""
    )
    parser.add_argument(
        "--raw_data_slam_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_v2_slam", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/fullFov_anno_3435", help=""
    )

    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=32, help="number of processing"
    )
    return parser.parse_args()

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def process(proc_ordinal, args, moment_ids):
    """"""
    for moment_id in tqdm.tqdm(moment_ids):
        #-------------------------------------------------------------
        slam_moment_dir = os.path.join(args.raw_data_dir, moment_id)
        P = Path(slam_moment_dir)
        
        if os.path.exists(slam_moment_dir):
            print("--- process {}".format(slam_moment_dir))
            cmds = []
            if P.owner() != "ma-user":
                cmd = "sudo chown -R ma-user {}".format(slam_moment_dir)
                cmds.append(cmd)
            if P.group() != "ma-group":
                cmd = "sudo chgrp -R ma-group {}".format(slam_moment_dir)
                cmds.append(cmd)
            print("--- number of cmds: {}".format(len(cmds)))
            # excecute command
            for cmd in cmds:
                state = os.system(cmd)
                if state != 0:
                    raise Exception("ERROR: [ {} ]: Not Finished!".format(cmd))
    return



def main(args):
    """"""
    # parse moment ids
    #------------------------------------------
    gt_list_file_path = os.path.join(args.gt_data_dir, "mmts_hasAll.list")
    moment_ids = []
    with open(gt_list_file_path) as f:
        for line in f: # 3435 moments
            moment_id = line.strip()
            if len(moment_id) != 36 or moment_id.count('-') != 4:
                print("ERROR: [ {} ]: Wrong Moment ID Format!".format(moment_id))
                continue
            moment_ids.append(moment_id)
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print(moment_ids[:5])
    # moment_ids = ["1a7ea4bc-4f8f-4d64-a020-4e4229110479"]

    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = moment_ids[i*split:]
        p = multiprocessing.Process(
            target=process,
            args=(i, args, moment_ids_split))
        p.start()
        print(f"ID of process p{i}: {p.pid}, {len(moment_ids_split)}")
        p_list.append(p)

    for p in p_list:
        p.join()
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())