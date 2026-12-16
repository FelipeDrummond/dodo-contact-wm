"""Modal images for Isaac Lab and RoTO.

RoTO's environment.yml pins Isaac Sim 4.5 / Isaac Lab 2.1, but those need Python 3.10,
which Modal's image builder no longer accepts. Isaac Sim 5.1 / Isaac Lab 2.3 need
Python 3.11 and keep the isaaclab 2.x API RoTO uses (see docs/decisions.md).
"""

import modal

ISAACSIM = "5.1.0"
ISAACLAB = "2.3.2.post1"

isaac_image = (
  modal.Image.from_registry("nvidia/cuda:12.8.1-runtime-ubuntu22.04", add_python="3.11")
  .apt_install(
    # X/GL libs Kit loads even when headless, plus the Vulkan loader.
    "libglu1-mesa", "libgl1", "libegl1", "libxrender1", "libxt6", "libsm6",
    "libice6", "libxrandr2", "libxi6", "libxinerama1", "libxcursor1", "libvulkan1",
    "libgomp1",  # OpenMP runtime; Isaac's USD libraries fail to load without it
  )
  .pip_install(
    "torch==2.7.0", "torchvision==0.22.0",
    index_url="https://download.pytorch.org/whl/cu128",
  )
  .pip_install(
    f"isaaclab[isaacsim,all]=={ISAACLAB}",
    f"isaacsim[all,extscache]=={ISAACSIM}",
    extra_index_url="https://pypi.nvidia.com",
  )
  .env({
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "ACCEPT_EULA": "Y",
    "PRIVACY_CONSENT": "Y",
    "NVIDIA_DRIVER_CAPABILITIES": "all",
  })
)

# RoTO and its RL library at the commits read for P0.4 / P0.2, installed editable as in
# RoTO's README. Its scripts (play.py, common_utils.py) live in /opt/roto/scripts.
ROTO_COMMIT = "0fa344e"
MULTIMODAL_RL_COMMIT = "4ac55e8"

roto_base_image = (
  isaac_image.apt_install("git")
  .run_commands(
    "git clone https://github.com/elle-miller/multimodal_rl.git /opt/multimodal_rl"
    f" && git -C /opt/multimodal_rl checkout {MULTIMODAL_RL_COMMIT}",
    "pip install -e /opt/multimodal_rl",
    "git clone https://github.com/elle-miller/roto.git /opt/roto"
    f" && git -C /opt/roto checkout {ROTO_COMMIT}",
    "pip install -e /opt/roto",
  )
)
# Build steps must come before local files are added, so extend roto_base_image, not this one.
roto_image = roto_base_image.add_local_python_source("dodo_contact_wm")
