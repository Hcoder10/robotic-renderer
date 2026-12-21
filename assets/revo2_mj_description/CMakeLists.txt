cmake_minimum_required(VERSION 3.10)

project(revo2_mj_description VERSION 1.0.0)

option(HONOR_INSTALL_PREFIX "Whether to install in CMAKE_INSTALL_PREFIX (for nix)" OFF)
option(SRC_MODE "Use files in the repository instead of installed files" OFF)

if(HONOR_INSTALL_PREFIX)
  set(MC_MUJOCO_SHARE_DESTINATION "${CMAKE_INSTALL_PREFIX}")
elseif(NOT TARGET mc_mujoco)
  find_package(mc_mujoco REQUIRED)
endif()

# Supported Revo2 models (Revo2 defaults to right hand)
set(revo2_models
    Revo2
    Revo2_LeftHand
    Revo2_RightHand
  revo2
  revo2_left_hand
  revo2_right_hand
)

foreach(MODEL IN LISTS revo2_models)
  if(MODEL STREQUAL "Revo2" OR MODEL STREQUAL "revo2" OR MODEL STREQUAL "Revo2_RightHand" OR MODEL STREQUAL "revo2_right_hand")
    set(MODEL_FILE "revo2_right_hand")
  elseif(MODEL STREQUAL "Revo2_LeftHand" OR MODEL STREQUAL "revo2_left_hand")
    set(MODEL_FILE "revo2_left_hand")
  else()
    set(MODEL_FILE "revo2_right_hand")
  endif()

  if(SRC_MODE)
    set(REVO2_XML_MODEL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/xml/${MODEL_FILE}.xml")
    set(REVO2_PDGAINS_PATH "${CMAKE_CURRENT_SOURCE_DIR}/pdgains/${MODEL_FILE}/PDgains_sim.dat")
  else()
    set(REVO2_XML_MODEL_PATH "${MC_MUJOCO_SHARE_DESTINATION}/revo2/xml/${MODEL_FILE}.xml")
    set(REVO2_PDGAINS_PATH "${MC_MUJOCO_SHARE_DESTINATION}/revo2/pdgains/${MODEL_FILE}/PDgains_sim.dat")
  endif()

  configure_file(mc_mujoco/revo2.in.yaml "${CMAKE_CURRENT_BINARY_DIR}/mc_mujoco/${MODEL}.yaml")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mc_mujoco/${MODEL}.yaml" DESTINATION "${MC_MUJOCO_SHARE_DESTINATION}")
endforeach()

install(DIRECTORY meshes DESTINATION "${MC_MUJOCO_SHARE_DESTINATION}/revo2" FILES_MATCHING PATTERN "*.STL")
install(DIRECTORY pdgains DESTINATION "${MC_MUJOCO_SHARE_DESTINATION}/revo2" FILES_MATCHING PATTERN "*.dat")
install(DIRECTORY xml DESTINATION "${MC_MUJOCO_SHARE_DESTINATION}/revo2" FILES_MATCHING PATTERN "*.xml")
