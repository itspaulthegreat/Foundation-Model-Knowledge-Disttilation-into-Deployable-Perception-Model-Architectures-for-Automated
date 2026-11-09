
# On cluster
remove extension ms-python.vscode-python-envs
export PYTHONPATH="${PWD}:${PWD}/projects:${PYTHONPATH}"
module load cuda/11.8.0
module load git/2.36.0-lfs
module load proxy4server-access/default
proxy_on

uv python install 3.8.5
uv python pin 3.8.5
uv sync

uv pip install --no-build-isolation mmcv-full==1.5.3 
<!-- uv pip install "git+https://github.com/open-mmlab/mmdetection3d.git@v1.0.0rc4" --no-build-isolation -->

git clone https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d
git checkout v1.0.0rc4
uv pip install --no-build-isolation -v -e . 

uv pip install pip
cd ../projects
pip install -v -e .

# aid400-mcap (MCAP visualisation) - use --no-deps to bypass torch>=2.0.0 conflict
uv pip install "git+https://github.boschdevcloud.com/bios-cr-aid/per.visualization.git@d72ac6e0c37b466f75bfbe9a51092ee140e46a7b" --no-deps


<!-- git clone https://github.com/open-mmlab/mmcv.git
MMCV_WITH_OPS=1 uv pip install --no-build-isolation -e . 
uv pip install -v -e projects/ --no-build-isolation  -->