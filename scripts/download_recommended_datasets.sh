#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-help}"
DATA_ROOT="${DATA_ROOT:-datasets}"

download_and_unpack_tgz() {
  local url="$1"
  local name="$2"
  mkdir -p "${DATA_ROOT}/tum"
  cd "${DATA_ROOT}/tum"
  wget -c "${url}"
  tar -xzf "${name}.tgz"
  cd - >/dev/null
}

download_and_unpack_zip() {
  local url="$1"
  local root="$2"
  local name="$3"
  mkdir -p "${DATA_ROOT}/${root}"
  cd "${DATA_ROOT}/${root}"
  wget -c "${url}"
  unzip -o "${name}.zip"
  cd - >/dev/null
}

case "${TARGET}" in
  bonn)
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_balloon.zip" "bonn" "rgbd_bonn_balloon"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_balloon2.zip" "bonn" "rgbd_bonn_balloon2"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_person_tracking.zip" "bonn" "rgbd_bonn_person_tracking"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_person_tracking2.zip" "bonn" "rgbd_bonn_person_tracking2"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_synchronous.zip" "bonn" "rgbd_bonn_synchronous"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_synchronous2.zip" "bonn" "rgbd_bonn_synchronous2"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_placing_nonobstructing_box.zip" "bonn" "rgbd_bonn_placing_nonobstructing_box"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_placing_nonobstructing_box2.zip" "bonn" "rgbd_bonn_placing_nonobstructing_box2"
    download_and_unpack_zip "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_placing_nonobstructing_box3.zip" "bonn" "rgbd_bonn_placing_nonobstructing_box3"
    ;;
  tum-dynamic)
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz" "rgbd_dataset_freiburg3_sitting_static"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_xyz.tgz" "rgbd_dataset_freiburg3_sitting_xyz"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_rpy.tgz" "rgbd_dataset_freiburg3_sitting_rpy"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_static.tgz" "rgbd_dataset_freiburg3_walking_static"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz" "rgbd_dataset_freiburg3_walking_xyz"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_rpy.tgz" "rgbd_dataset_freiburg3_walking_rpy"
    ;;
  tum-static)
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz" "rgbd_dataset_freiburg3_long_office_household"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz" "rgbd_dataset_freiburg1_desk"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk2.tgz" "rgbd_dataset_freiburg1_desk2"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz" "rgbd_dataset_freiburg1_room"
    download_and_unpack_tgz "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_xyz.tgz" "rgbd_dataset_freiburg2_xyz"
    ;;
  replica)
    mkdir -p "${DATA_ROOT}"
    cd "${DATA_ROOT}"
    wget -c "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"
    unzip -o Replica.zip
    rm -rf replica
    mv Replica replica
    cd - >/dev/null
    ;;
  scannet)
    cat <<'MSG'
ScanNet requires accepting the official terms before downloading.
After downloading raw scans, edit scripts/scannet_preprocess.py from the 2DGS-SLAM repository:
  raw_folder = /path/to/scannet/scans
  processed_folder = /path/to/datasets/scannet
Then run that script to produce:
  datasets/scannet/<scene>/{rgb/,depth/,intrinsic.txt,gt_pose.txt}
Recommended scenes:
  scene0000_00 scene0054_00 scene0059_00 scene0106_00
  scene0169_00 scene0181_00 scene0207_00 scene0233_00
MSG
    ;;
  help|*)
    cat <<'MSG'
Usage:
  DATA_ROOT=/path/to/datasets bash scripts/download_recommended_datasets.sh bonn
  DATA_ROOT=/path/to/datasets bash scripts/download_recommended_datasets.sh tum-dynamic
  DATA_ROOT=/path/to/datasets bash scripts/download_recommended_datasets.sh tum-static
  DATA_ROOT=/path/to/datasets bash scripts/download_recommended_datasets.sh replica
  bash scripts/download_recommended_datasets.sh scannet
MSG
    ;;
esac
