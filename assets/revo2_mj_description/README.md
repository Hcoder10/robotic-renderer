# revo2_mj_description

This package provides Revo2 hand models for [mc_mujoco](https://github.com/rohanpsingh/mc_mujoco), in the same spirit as `g1_mj_description`.

It installs:

- `Revo2.yaml` (default alias to right hand)
- `Revo2_LeftHand.yaml`
- `Revo2_RightHand.yaml`
- lowercase aliases: `revo2.yaml`, `revo2_left_hand.yaml`, `revo2_right_hand.yaml`
- model assets under `revo2/` (`xml`, `meshes`, `pdgains`)

## Models

- `Revo2` (default): right hand
- `Revo2_LeftHand`: left hand
- `Revo2_RightHand`: right hand

## Requirements

- `mc_rtc`
- `mc_mujoco`

## Install

Build/install this package the same way you build your other local packages.

If you use a standalone CMake workflow:

```bash
cd revo2_mj_description
mkdir -p build
cd build
cmake ..
make install
```

If you install into a custom prefix/workspace install folder, pass your preferred `CMAKE_INSTALL_PREFIX` as usual.

## Usage with mc_rtc + mc_mujoco

Set one of the model names in your `mc_rtc.yaml`:

```yaml
MainRobot: Revo2
# MainRobot: Revo2_LeftHand
# MainRobot: Revo2_RightHand
```

Then run:

```bash
mc_mujoco
```

## Notes

- `Revo2` maps to the right-hand model by default.
- PD gains are provided in `pdgains/revo2_left_hand/PDgains_sim.dat` and `pdgains/revo2_right_hand/PDgains_sim.dat`.
- XML files are generated from the Revo2 URDF models and stored in `xml/` for `mc_mujoco` loading.