import os, json, glob, tqdm, argparse, random
import numpy as np
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def parse_args():
    """"""
    parser = argparse.ArgumentParser(
        description="",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    #----------------------------------------------------------------------------------------------------------------------------
    parser.add_argument(
        "--gt_data_dir", type=str, default=r"/mnt/luci-nas/jiangwei/workspace/SurroundOcc/data/fullFov_anno_3435", help=""
    )
    return parser.parse_args()


def write_mmts(moment_ids, txt_path):
    """"""
    with open(txt_path, "w") as f:
        f.write("\n".join(moment_ids))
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
            moment_ids.append(moment_id)
    moment_ids = sorted(moment_ids)
    print("--- number of moment ids: {}".format(len(moment_ids)))
    print("--- five head moment ids: \n", moment_ids[:5])
    
    # 
    #---------------------------------------------
    np.random.seed(123)
    indices = np.arange(len(moment_ids))
    np.random.shuffle(indices)
    num_val = 200
    moment_ids = np.array(moment_ids)
    for split in ["train", "val"]:
        split_txt_path = os.path.join(args.gt_data_dir, "mmts_{}.list".format(split))
        if os.path.exists(split_txt_path):
            os.remove(split_txt_path)
        split_moment_ids = moment_ids[indices[:-num_val]] if split == "train" else \
            moment_ids[indices[-num_val:]]
        split_moment_ids = split_moment_ids.tolist()
        write_mmts(split_moment_ids, split_txt_path)
    
    


    return
        

#+++++++++++++++++++++++++++++++++++++++++++++++++
if __name__ == "__main__":
    main(parse_args())
    