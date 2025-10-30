# -*- coding: utf-8 -*-
# @author: Jiang Wei
# @date: 2023/06/09
#**************************************************************************************
import os, json, glob, shutil, tqdm, cv2, argparse, uuid, pickle, torch, yaml, copy
import numpy as np
import pandas as pd


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="Collect GT INFOs for the whole Rbs(chenchao) Occupancy Dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_v2", help=""
    )
    parser.add_argument(
        "--occ_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/rbs_occ_v0.0.1", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/rbs_occ_v0.0.1_vis", help=""
    )
    parser.add_argument(
        "--save_video_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/rbs_occ_v0.0.1_vis_video", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/fullFov_anno_3435", help=""
    )
    parser.add_argument(
        "--split", type=str, default="val", help=""
    )
    
    parser.add_argument(
        "--modes", type=str, nargs="+", default=['fv', 'bev'], help=""
    )
    
    # multi_processing
    #---------------------------------------------------------------------------------
    parser.add_argument(
        "--n_proc", type=int, default=8, help="number of processing"
    )
    return parser.parse_args()


# main functions
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def main(args):
    """"""
    # read moments whose already have generated occ files
    occ_moment_ids = os.listdir(args.occ_dir)
    print("--- number of occ moment ids: {}".format(len(occ_moment_ids)))
    gt_list_file_path = os.path.join(
        args.gt_data_dir, "mmts_{}.list".format(args.split))
    moment_ids = []
    with open(gt_list_file_path) as f:
        for line in f: # 3435 moments
            moment_id = line.strip()
            if len(moment_id) != 36 or moment_id.count('-') != 4:
                print("ERROR: [ {} ]: Novalid Moment ID Format!".format(moment_id))
                continue
            if moment_id in occ_moment_ids:
                moment_ids.append(moment_id)
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids in split {}: {}".format(args.split, len(moment_ids)))

    # initialize save dir
    #---------------------------------------
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    if not os.path.exists(args.save_video_dir):
        os.makedirs(args.save_video_dir)
        
    video_paths = glob.glob(os.path.join(args.save_video_dir, "*_vis.mp4"))
    vis_moment_ids = []
    for video_path in tqdm.tqdm(video_paths):
        video_name = os.path.basename(video_path)
        moment_id = video_name.split('_')[0]
        vis_moment_ids.append(moment_id)
    print("--- number of moment ids which have been rendered {}: {}".format(args.split, len(vis_moment_ids)))
    
    unfinished_moment_ids = list(set(moment_ids) - set(vis_moment_ids))
    print("--- number of unfinished moment ids: {} \n".format(len(unfinished_moment_ids)))
    for moment_id in unfinished_moment_ids:
        print(moment_id)
    
    return

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == '__main__':
    main(parse_args())
