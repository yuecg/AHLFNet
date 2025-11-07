# AHLFNet

AHLFNet: Adaptive High–Low Frequency Collaborative Auxiliary Feature Alignment Network

The preliminary [official implementation](https://github.com/yuecg/AHLFNet) of our AHLFNet paper "Adaptive High–Low Frequency Collaborative Auxiliary Feature Alignment Network")

 

[]

## Abstract

Dense image prediction tasks require both strong semantic category information and precise boundary delineation in order to be
effectively applied to downstream applications. However, existing networks typically fuse deep coarse features with adjacent fine
features directly through upsampling. Such a straightforward upsampling strategy not only blurs boundaries due to the loss of
high-frequency information, but also amplifies intra-class conflicts caused by high-frequency interference within the same object.
To address these issues, this paper proposes an Adaptive High–Low Frequency Collaborative Auxiliary Feature Alignment Network(AHLFNet),
which consists of an Adaptive Low-Frequency Multi-Kernel Smoothing Unit(ALFU), a Gate-Controlled Selector(GCS),
and an Adaptive High-Frequency Edge Enhancement Unit(AHFU). The ALFU suppresses high-frequency components
within objects, mitigating interference during upsampling and thereby reducing intra-class conflicts. The GCS adaptively chooses
suitable convolutional kernels based on the size of similar regions to ensure accurate upsampled features. The AHFU preserves
high-frequency details from low-level features, enabling more refined boundary delineation. Extensive experiments demonstrate
that the proposed network achieves state-of-the-art performance across various downstream tasks.



## Highlight

We introduce a novel framework to address intra-class conflict and edge drift in existing feature fusion methods. This framework ensures both strong semantic discriminability and fine boundary precision, making it wellsuited for dense prediction tasks
The proposed AHLFNet integrates three key components:(1) an ALFU, which dynamically selects convolution kernels to suppress high-frequency interference and reduce intra-class conflict; (2) a GCS, which adaptively determines kernel size through similarity analysis to ensure smooth and consistent upsampled features; and (3) an AHFU, which compensates for boundary details lost during downsampling, thereby improving edge localization accuracy.
Extensive experiments demonstrate that the proposed method yields significant performance improvements in object detection, instance segmentation, and semantic segmentation. Consistent gains are achieved across benchmark datasets including COCO, ADE20K, and Cityscapes, validating the effectiveness and robustness of our approach.





- **2025-3-15** 💻 mmcv installation: 

  ```
  mmcv installation：
  mmcv 1.x 
  pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html
  Ref: https://mmcv.readthedocs.io/en/master/get_started/installation.html
  
  mmcv 2.x
  pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.4/index.html
  Ref: https://mmcv.readthedocs.io/en/latest/get_started/installation.html


  


```python
ff = AHLFNet(hr_channels=64, lr_channels=64)
hr_feat = torch.rand(1, 64, 32, 32)
lr_feat = torch.rand(1, 64, 16, 16)
_, hr_feat, lr_feat = ff(hr_feat=hr_feat, lr_feat=lr_feat) # lr_feat [1, 64, 32, 32]
```

**Where should I integrate AHLFNet**

You should integrate AHLFNet wherever you need to perform upsampling. AHLFNet is capable of fully utilizing both low and high-resolution features, it can very effectively recover high-resolution, semantically accurate features from low-resolution high-level features, while enhancing the details of high-resolution low-level features.

Example of the <u>concat</u> version for feature fusion (SegNeXt, SegFormer):

You can refer to [ham_head.py](./SegNeXt/mmseg/models/decode_heads/ham_head.py).

```python
x1, x2, x3, x4 = backbone(img) #x1, x2, x3, x4 in 1/4, 1/8, 1/16, 1/32
x1, x2, x3, x4 = conv1x1(x1), conv1x1(x2), conv1x1(x3), conv1x1(x4) # channel=c
ff1 = AHLFNet(hr_channels=c, lr_channels=c)
ff2 = AHLFNet(hr_channels=c, lr_channels=2 * c)
ff3 = AHLFNet(hr_channels=c, lr_channels=3 * c)
_, x3, x4_up = ff1(hr_feat=x3, lr_feat=x4)
_, x2, x34_up = ff2(hr_feat=x2, lr_feat=torch.cat([x3, x4_up]))
_, x1, x234_up = ff3(hr_feat=x1, lr_feat=torch.cat([x2, x34_up]))
x1234 = torch.cat([x1, x234_up] # channel=4c, 1/4 img size
```

Another example of the <u>concat</u> version for feature fusion (You may try for UNet):

```python
x1, x2, x3, x4 = backbone(img) #x1, x2, x3, x4 in 1/4, 1/8, 1/16, 1/32
x1, x2, x3, x4 = conv1x1(x1), conv1x1(x2), conv1x1(x3), conv1x1(x4) # conv1x1s in original FPN to align channel=c
ff1 = AHLFNet(hr_channels=c, lr_channels=c)
ff2 = AHLFNet(hr_channels=c, lr_channels=c)
ff3 = AHLFNet(hr_channels=c, lr_channels=c)
y4 = x4 # channel=c
_, x3, y4_up = ff1(hr_feat=x3, lr_feat=y4)
y3 = conv(torch.cat([x3 + y4_up])) # channel=c
_, x2, y3_up = ff2(hr_feat=x2, lr_feat=y3)
y2 = conv(torch.cat([x2 + y3_up])) # channel=c
_, x2, y2_up = ff3(hr_feat=x1, lr_feat=y2)
y1 = conv(torch.cat([x1 + y2_up])) # channel=c
```

Example of the <u>add</u> version for feature fusion  (FPN-based methods):

You can refer to [FPN.py](./mmdetection/mmdet/models/necks/fpn_carafe.py).

```Python
x1, x2, x3, x4 = backbone(img) #x1, x2, x3, x4 in 1/4, 1/8, 1/16, 1/32
x1, x2, x3, x4 = conv1x1(x1), conv1x1(x2), conv1x1(x3), conv1x1(x4) # conv1x1s in original FPN to align channel=c
ff1 = AHLFNet(hr_channels=c, lr_channels=c)
ff2 = AHLFNet(hr_channels=c, lr_channels=c)
ff3 = AHLFNet(hr_channels=c, lr_channels=c)
y4 = x4
_, x3, y4_up = ff1(hr_feat=x3, lr_feat=y4)
y3 = x3 + y4_up
_, x2, y3_up = ff2(hr_feat=x2, lr_feat=y3)
y2 = x2 + y3_up
_, x2, y2_up = ff3(hr_feat=x1, lr_feat=y2)
y1 = x1 + y2_up
```

The **AHLFNet** relies on mmcv libarary, you can install mmcv-full by: 

```
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.5.3 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
```

You can refer to https://mmcv.readthedocs.io/en/v1.7.0/get_started/installation.html and select the appropriate installation command depending on the type of system, CUDA version, PyTorch version, and MMCV version.

**Tips:**

MMData installation may be annoying, and although the adaptive low/high-filter in AHLFNet can use `torch.nn.functional.unfold` as a replacement (you can try), it may consume a large amount of GPU memory. Therefore, I suggest using MMData for efficiency.

### **Semantic Segmentation**

#### SegNeXt

Code of [SegNeXt](./SegNeXt)

Core modification: 

[AHLFNet.py](./AHLFNet/SegNeXt/mmseg/models/decode_heads/AHLFNet.py)

[ham_head.py](./SegNeXt/mmseg/models/decode_heads/ham_head.py)

| Method               | Backbone | Lr Schd | mIoU     |
| -------------------- | -------  | ------- | -------- |
| SegNeXt              | MSCAN-T  | 160k    | 79.8     |
| SegNeXt +AHLFNet | MSCAN-T      | 160k    | 80.7 |

Checkpoint:

| Method               | Backbone | mIoU                     | Configs                                                      | Links                                                        |
| -------------------- | -------- | ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| SegNeXt + AHLFNet | MSCAN-T  | **80.7**  | [config](./SegNeXt/local_configs/segnext/tiny/segnext.tiny.AHLFNet.512x512.ade.160k.py) | [ckpt](通过网盘分享的文件：SegNetXt+AHLPNet-+MSCAN-T-80.7.pth: https://pan.baidu.com/s/1ZMUtTXm-IahmOG04dM6UAw?pwd=wt8w 提取码: wt8w 
  |

Note:

The original SegNeXt code can be found [here](https://github.com/Visual-Attention-Network/SegNeXt).

Our code is based on [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). You can install mmseg by:

```
pip install mmsegmentation==0.24.1
```

Please refer to [get_started.md](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/get_started.md#installation) for more details on installation, and [dataset_prepare.md](https://github.com/open-mmlab/mmsegmentation/blob/main/docs/en/user_guides/2_dataset_prepare.md#prepare-datasets) for information on dataset preparation. For further details on code usage, you can refer to [this](https://github.com/raoyongming/HorNet/tree/master/semantic_segmentation).

You can install mmcv-full by: 

```
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.5.3 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
```

For more details on installing and using SegNeXt, please refer to the [README](./SegNeXt/README.md) file.



#### Mask2Former

[Code of Mask2Former](./Mask2Former)

Core modification: 

[AHLFNet.py](./Mask2Former/mask2former/modeling/pixel_decoder/AHLFNet.py)

[msdeformattn.py](./Mask2Former/mask2former/modeling/pixel_decoder/msdeformattn.py)

| Mask2Former           | Backbone | mIoU            |
| --------------------- | -------- | --------------- |
| Bilinear              | ResNet-50   | 79.4            |
| **AHLFNet (Ours)** | ResNet-50   | 80.5 |
| Bilinear              | ResNet-101   | 80.1            |
| **AHLFNet (Ours)** | ResNet-101   | 80.9 |



Checkpoint:

| Mask2Former | Backbone | mIoU            | Configs | Links |
| ---------------------- | -------- | --------------- | ---------------------- | ---------------------- |
| **AHLFNet**  | ResNet50   | **80.5**  | [config](./Mask2Former/configs/ade20k/semantic-segmentation/swin/maskformer2_AHLFNet_ResNet50_base_IN21k_384_bs16_160k_res640.yaml) | [ckpt](Mask2Former-R50-80.5.pth: https://pan.baidu.com/s/1efMx68_YvH47IKeQDO2bEQ?pwd=d45a 提取码: d45a)  |
| **AHLFNet**  | ResNet101   | **80.9** | [config](./Mask2Former/configs/ade20k/semantic-segmentation/swin/maskformer2_AHLFNet_ResNet101_large_IN21k_384_bs16_160k_res640.yaml) |  [ckpt](Mask2Former-R101-80.9.pth: https://pan.baidu.com/s/1o0axi7ZytJLC3W8ptV7KDQ?pwd=gdx7 提取码: gdx7 ) |



Note：

Install [Mask2Former](https://github.com/facebookresearch/Mask2Former?tab=readme-ov-file).

See [Preparing Datasets for Mask2Former](https://github.com/facebookresearch/Mask2Former/blob/main/datasets/README.md).

See [Getting Started with Mask2Former](https://github.com/facebookresearch/Mask2Former/blob/main/GETTING_STARTED.md).

See [installation instructions](https://github.com/facebookresearch/Mask2Former/blob/main/INSTALL.md).

For more details on installing and using Mask2Former, please refer to the [README](./Mask2Former/README.md) file.



### **Object Detection**

Code for Faster R-CNN, Mask R-CNN, Panoptic FPN: [Here](./mmdetection) (mmdet==2.28.1)

| Faster R-CNN（Detection） | Backbone | AP       |
| ------------------------- | -------- | -------- |
| Nearest                   | R50      | 37.5     |
| Deconv                    | R50      | 37.3     |
| PixelShuffle              | R50      | 37.5     |
| CARAFE                    | R50      | 38.6     |
| IndexNet                  | R50      | 37.6     |
| A2U                       | R50      | 37.3     |
| FADE                      | R50      | 38.5     |
| SAPA-B                    | R50      | 37.8     |
| DySample-S+               | R50      | 38.6     |
| DySample+                 | R50      | 38.7     |
| **AHLFNet (Ours)**     | R50      | **39.4** |


Checkpoint:

| Faster R-CNN   | Backbone   | Box AP                   | Configs                                                      | Links                                                        |
| -------------- | ---------- | ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **AHLFNet** | ResNet-50  | **39.4**  | [config](./mmdetection/configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco_AHLFNet.py) | [ckp：Faster-Rcnn-ResNet50-39.4.pth https://pan.baidu.com/s/1RSlpfE3gHjUUTfU6MeTkHQ?pwd=cq8y 提取码: cq8y ] |




### **Instance Segmentation**

| Model                 | Backbone | Box AP   | Mask AP  |
| --------------------- | -------- | -------- | -------- |
| Nearest               | R50      | 38.3     | 34.7     |
| Deconv                | R50      | 37.9     | 34.5     |
| PixelShuffle          | R50      | 38.5     | 34.8     |
| CARAFE                | R50      | 39.2     | 35.4     |
| IndexNet              | R50      | 38.4     | 34.7     |
| A2U                   | R50      | 38.2     | 34.6     |
| FADE                  | R50      | 39.1     | 35.1     |
| SAPA-B                | R50      | 38.7     | 35.1     |
| DySample-S+           | R50      | 39.3     | 35.5     |
| DySample+             | R50      | 39.6     | 35.7     |
| **AHLFNet (Ours)** | R50      | **40.0** | **36.0** |




Checkpoint:

| Mask R-CNN     | Backbone   | Mask AP  | Configs                                                      | Links                                                        |
| -------------- | ---------- | -------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **AHLFNet** | ResNet-50  | **36.0** | [config](./mmdetection/configs/mask_rcnn/mask_rcnn_r50_fpn_1x_coco_AHLFNet.py) | [ckpt：MaskRcnn-r50-40.0.pth: https://pan.baidu.com/s/1kCaqA5txtN9SqpMTk3MhGA?pwd=q8bt 提取码: q8bt]|















## Acknowledgment

This code is built using [mmsegmentation](https://github.com/open-mmlab/mmsegmentation), [Mask2Former](https://github.com/facebookresearch/Mask2Former), [mmdetection](https://github.com/open-mmlab/mmdetection/tree/dev-2.x) libraries.
