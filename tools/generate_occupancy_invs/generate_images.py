# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch, yaml, copy
import numpy as np
import pandas as pd

import multiprocessing
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Collect GT INFOs for the whole Invs Occupancy Dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_invs", help=""
    )
    
    parser.add_argument(
        "--occ_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/backups/invs_occ_v0.0.3/invs_occ_train", help=""
    )

    #------------------------------------------------
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=32, help="number of processing"
    )
    return parser.parse_args()

def process(proc_ordinal, args, moment_ids):
    """"""
    for moment_id in tqdm.tqdm(moment_ids):
        print("--- moment id: {}".format(moment_id))
        moment_dir = os.path.join(args.raw_data_dir, moment_id)
        occ_moment_dir = os.path.join(args.occ_dir, moment_id)
        occ_paths = glob.glob(os.path.join(occ_moment_dir, "*semantic.npy"))
        if len(occ_paths) == 0:
            print("INFO: [ {} ]: No OGM GT FIles".format(occ_moment_dir))
            continue

        # load meta info dict
        #---------------------------------------------------------
        meta_path = os.path.join(moment_dir, "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        metas = dict()
        for frame_meta in meta:
            metas[frame_meta['lidar_timestamp']] = frame_meta
        

        #-------------------------------------------------------------
        # resolution of all cams are (1080, 1920, 3)
        cam_types = [
            'obstacle',
            'narrow',
            'wide', # corresponding image is not download or not exist?
            'left-fisheye',
            'right-fisheye',
            'spherical-left-backward',
            'spherical-right-backward',
        ]
        occ_paths = sorted(occ_paths, 
            key=lambda occ_path: float(os.path.basename(occ_path).split("-")[0]))
        for occ_path in occ_paths:
            lidar_timestamp = os.path.basename(occ_path).split("-")[0]
            frame_dir = os.path.join(occ_moment_dir, "{}-NOCOMP".format(lidar_timestamp))
            if not os.path.exists(frame_dir):
                os.makedirs(frame_dir)
            img_dict = dict()
            for cam_type in cam_types:
                sub_img_path = metas[lidar_timestamp]["camera_{}".format(cam_type)]
                if sub_img_path == "-1":
                    img_dict[cam_type] = np.zeros((1080, 1920, 3), dtype=np.uint8)
                    continue
                img_path = os.path.join(moment_dir, sub_img_path)
                img = cv2.imread(img_path)
                img_dict[cam_type] = img
                save_img_path = os.path.join(frame_dir, 
                    "{}_{}".format(cam_type, os.path.basename(img_path)))
                if os.path.exists(save_img_path):
                    continue
                else:
                    shutil.copy(img_path, save_img_path)
            # concat
            save_path = os.path.join(occ_moment_dir, "{}-NOCOMP.jpg".format(lidar_timestamp))
            if os.path.exists(save_path):
                continue
            else:
                row1 = cv2.hconcat([
                    img_dict['obstacle'], img_dict['narrow'], 
                    img_dict['wide'], np.zeros_like(img_dict['obstacle'])])
                row2 = cv2.hconcat([
                    img_dict['left-fisheye'], img_dict['right-fisheye'], 
                    img_dict['spherical-left-backward'], img_dict['spherical-right-backward']])
                whole_img = cv2.vconcat([row1, row2]) 
                cv2.imwrite(save_path, whole_img)
    return

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def main(args):
    """"""
    # 
    moment_ids = os.listdir(args.occ_dir)
    print("--- number of moment ids: {}".format(len(moment_ids)))

    # multiprocessing: consuming
    #----------------------------------------------------------------------
    split = len(moment_ids) // args.n_proc
    p_list = []
    for i in range(args.n_proc):
        if i < args.n_proc - 1:
            moment_ids_split = moment_ids[i*split: (i+1)*split]
        else:
            moment_ids_split = moment_ids[i*split:]
        print("--- {} processing, {} moments".format(i, len(moment_ids_split)))
        p = multiprocessing.Process(
            target=process,
            args=(i, args, moment_ids_split))
        p.start()
        print(f"ID of process p{i}: {p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()

    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())
