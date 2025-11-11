  git add submodule git@github.com:facebookresearch/SlowFast.git 2efb99faa254075b4e28d3d4f313052b51da05bc
  or
  git submodule update --init 

  python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
  cd SlowFast  python setup.py build develop

  git clone https://github.com/facebookresearch/pytorchvideo.git
  pip install -e pytorchvideo


  add "video_backbone_config":"videobackbone/configs/MVITv2_S_16x4.yaml" to config for blip2