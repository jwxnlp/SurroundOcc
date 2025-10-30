import os, json, glob, shutil, tqdm, argparse, pickle, time

import multiprocessing
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_v2", help=""
    )
    parser.add_argument(
        "--slam_tool_dir", type=str, default=r"/mnt/luci-nas/jiangwei/bin/rbs_slam_73621e", help=""
    )
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/fullFov_anno_3435", help=""
    )
    parser.add_argument(
        "--save_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_v2_slam", help=""
    )
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=24, help="number of processing"
    )
    return parser.parse_args()


def check_finish(save_dir, raw_data_dir, moment_id):
    """"""
    
    moment_dir = os.path.join(raw_data_dir, moment_id)
    num_pcd_files = len(glob.glob(os.path.join(moment_dir, "lidar_points", "*.pcd")))
    num_gt_files = len(glob.glob(os.path.join(moment_dir, "2d_3d_bounding_box_slam", "*.json")))

    # check
    #---------------------------------------------------------------------------------
    save_moment_dir = os.path.join(save_dir, moment_id)
    finish = False
    if os.path.exists(save_moment_dir):
        ego_pose_slam_dir = os.path.join(save_moment_dir, "ego_pose_slam")
        lidar_points_slam_dir = os.path.join(save_moment_dir, "lidar_points_slam")
        merged_pcd_paths = glob.glob(os.path.join(save_moment_dir, "*_merged.pcd"))

        # judge whether has been done
        if len(merged_pcd_paths) == 1 and \
            os.path.exists(merged_pcd_paths[0]) and \
            os.path.exists(ego_pose_slam_dir) and \
            os.path.exists(lidar_points_slam_dir):
            num_ego_pose_slam_files = len(glob.glob(os.path.join(ego_pose_slam_dir, "*.txt")))
            num_lidar_points_slam_files = len(glob.glob(os.path.join(lidar_points_slam_dir, "*.pcd")))
            if num_ego_pose_slam_files == num_gt_files and \
                num_lidar_points_slam_files == num_gt_files:
                finish = True
        # if not finish:
        #     shutil.rmtree(save_moment_dir) # clean
    return finish


def main(args):
    """"""
    # load gts
    #---------------------------------------------------
    # parse moment ids
    #------------------------------------------
    gt_list_file_path = os.path.join(args.gt_data_dir, "mmts_hasAll.list")
    moment_ids = []
    with open(gt_list_file_path) as f:
        for line in f: # 3435 moments
            moment_id = line.strip()
            if len(moment_id) != 36 or moment_id.count('-') != 4:
                print("ERROR: [ {} ]: Novalid Moment ID Format!".format(moment_id))
                continue
            moment_ids.append(moment_id)
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print("--- five head moment ids: \n", moment_ids[:5])
    # moment_ids = ["1a7ea4bc-4f8f-4d64-a020-4e4229110479"]
    # moment_ids = ["001cecc5-6aec-4515-bd00-df3aa77b949d"]

    #
    #---------------------------------------------
    if not os.path.exists(args.save_dir):
        raise Exception("ERROR: [ {} ]: Not Exist!".format(args.save_dir))
    
    # check
    #------------------------------------------------------------
    f = open(os.path.join(
        os.path.dirname(args.save_dir), 
        "unfinished_moments_{}.txt".format(os.path.basename(args.slam_tool_dir))), "w")
    unfinished_moment_ids = []
    for moment_id in tqdm.tqdm(moment_ids):
        save_moment_dir = os.path.join(args.save_dir, moment_id)
        if not os.path.exists(save_moment_dir):
            unfinished_moment_ids.append(moment_id)
            f.write("{}\n".format(moment_id))
        else:
            if check_finish(args.save_dir, args.raw_data_dir, moment_id):
                print("INFO: [ {} ]: SLAM Already Exists!".format(moment_id))
            else:
                # save_moment_dir = os.path.join(args.save_dir, moment_id)
                # shutil.rmtree(save_moment_dir) # clean
                unfinished_moment_ids.append(moment_id)
                f.write("{}\n".format(moment_id))
    f.close()
    print("--- number of unfinished moment ids: {}".format(len(unfinished_moment_ids)))
    return
        

#+++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == "__main__":
    main(parse_args())
    