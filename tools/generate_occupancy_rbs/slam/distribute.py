import os, json, glob, shutil, tqdm, argparse

import multiprocessing
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--raw_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/centerpoint/data/inceptio_lidar/raw_data_v2", help=""
    )
    parser.add_argument(
        "--chariot_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/raw_data_v2_chariot", help=""
    )
    # multi_processing
    parser.add_argument(
        "--n_proc", type=int, default=1, help="number of processing"
    )
    return parser.parse_args()


def process(proc_ordinal, args, moment_ids):
    """"""
    for moment_id in tqdm.tqdm(moment_ids):
        # dense pose file
        dense_pose_json_path = os.path.join(
            args.chariot_dir, moment_id, 
            "parsed", "localization_result.json")
        if not os.path.exists(dense_pose_json_path):
            raise Exception("ERROR: [ {} ]: chariot not download!".format(dense_pose_json_path))
        # copy dense pose file from chariot_dir to raw_data_dir
        raw_moment_dir = os.path.join(args.raw_data_dir, moment_id)
        if not os.path.exists(os.path.join(raw_moment_dir, "localization_result.json")):
            shutil.copy(dense_pose_json_path, raw_moment_dir)
        # sensor_factory_calibration.yaml
        calib_yaml_path = os.path.join(
            args.chariot_dir, moment_id, 
            "calibration", "sensor_factory_calibration.yaml")
        if not os.path.exists(calib_yaml_path):
            raise Exception("ERROR: [ {} ]: chariot not download!".format(calib_yaml_path))
        # copy
        if not os.path.exists(os.path.join(raw_moment_dir, "sensor_factory_calibration_slam.yaml")):
            shutil.copy(calib_yaml_path, 
                os.path.join(raw_moment_dir, "sensor_factory_calibration_slam.yaml"))
    return


def main(args):
    """"""
    # parse moment ids
    #--------------------------------------------------------
    moment_ids = os.listdir(args.chariot_dir)
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print(moment_ids[:5])
    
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
        print(f"ID of process p{i}: {p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
    

    return
        

#+++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == "__main__":
    main(parse_args())
    